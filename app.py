import os
import re
import sys
import json
import math
import time
import subprocess
from collections import Counter
import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_from_directory
from playwright.sync_api import sync_playwright

load_dotenv()

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
VIDEO_DIR = os.path.join(BASE_DIR, "videos")
RAG_DB_PATH = os.path.join(BASE_DIR, "rag_db.json")
PROFILE_DIR = os.path.join(BASE_DIR, "pixverse_profile")

for d in (UPLOAD_DIR, VIDEO_DIR):
    os.makedirs(d, exist_ok=True)

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))


# --- 1. Lightweight Persistent Vector RAG Engine ---
def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def cosine_sim(text_a, text_b):
    va = Counter(tokenize(text_a))
    vb = Counter(tokenize(text_b))
    if not va or not vb:
        return 0.0
    common = set(va.keys()) & set(vb.keys())
    dot = sum(va[k] * vb[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in va.values()))
    norm_b = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (norm_a * norm_b) if (norm_a and norm_b) else 0.0


def load_rag_rules():
    if not os.path.exists(RAG_DB_PATH):
        seed = [
            {
                "id": "rule_1",
                "tag": "camera_pan",
                "text": "Maintain steady tripod-like camera pan, natural daylight consistency, zero morphing artifacts.",
            },
            {
                "id": "rule_2",
                "tag": "keyframe_transition",
                "text": "Interpolate smooth physical motion between consecutive frames while preserving object geometry.",
            },
            {
                "id": "rule_3",
                "tag": "hardware_scene",
                "text": "Keep technical details, road lanes, and scene surfaces sharp with subtle cinematic lighting.",
            },
        ]
        save_rag_rules(seed)
        return seed
    with open(RAG_DB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_rag_rules(rules):
    with open(RAG_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2, ensure_ascii=False)


def query_rag(goal, top_k=2):
    rules = load_rag_rules()
    scored = []
    for r in rules:
        score = cosine_sim(goal, f"{r.get('tag', '')} {r.get('text', '')}")
        scored.append((score, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = [item for item in scored[:top_k] if item[0] > 0] or scored[:1]
    return top


# --- 2. PixVerse Web UI Automation via Playwright ---
def try_cloud_video_api(api_url, api_key, model_name, prompt_text, first_path, out_mp4_path, duration=5):
    """
    Automates PixVerse Web UI using the saved persistent browser session in ./pixverse_profile
    to upload first_path, generate an image-to-video clip, and save the MP4 to out_mp4_path.
    """
    if not os.path.exists(PROFILE_DIR):
        return False, "pixverse_profile not found. Run save_pixverse_session.py first."

    is_windows = sys.platform.startswith("win")
    launch_kwargs = {
        "user_data_dir": PROFILE_DIR,
        "headless": False,
        "accept_downloads": True,
        "ignore_default_args": ["--enable-automation"],
        "args": [
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-blink-features=AutomationControlled",
        ],
        "viewport": {"width": 1280, "height": 800},
    }
    if is_windows:
        launch_kwargs["channel"] = "msedge"

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch_persistent_context(**launch_kwargs)
            page = browser.pages[0] if browser.pages else browser.new_page()
            page.goto("https://app.pixverse.ai/create/image-text", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(4000)

            if "login" in page.url.lower() or "register" in page.url.lower():
                browser.close()
                return False, "PixVerse session expired. Run save_pixverse_session.py again."

            # 1. Upload image to file input
            file_inputs = page.locator("input[type='file']")
            if file_inputs.count() == 0:
                browser.close()
                return False, "Could not find image upload input on PixVerse page."
            file_inputs.first.set_input_files(os.path.abspath(first_path))
            page.wait_for_timeout(3000)

            # 2. Enter prompt
            prompt_box = page.locator("textarea").first
            if prompt_box.count() > 0:
                prompt_box.fill(prompt_text[:500])
                page.wait_for_timeout(1000)

            # 3. Click Create / Generate button (with container button fallback)
            create_btn = page.locator("button:has-text('Create'), button:has-text('Generate')").last
            if create_btn.count() > 0:
                create_btn.click(force=True)
            else:
                clicked = page.evaluate("""() => {
                    const ta = document.querySelector('textarea');
                    if (!ta) return false;
                    let container = ta.parentElement;
                    for (let i = 0; i < 6 && container; i++) {
                        const btns = Array.from(container.querySelectorAll('button')).filter(b => !b.disabled);
                        if (btns.length > 0) {
                            btns[btns.length - 1].click();
                            return true;
                        }
                        container = container.parentElement;
                    }
                    return false;
                }""")
                if not clicked:
                    page.keyboard.press("Enter")

            # 4. Wait up to ~3 minutes for generated <video> element with new src URL
            video_url = None
            existing_srcs = set(
                page.eval_on_selector_all("video", "els => els.map(e => e.src || e.currentSrc).filter(Boolean)")
            )

            for _ in range(36):
                page.wait_for_timeout(5000)
                current_srcs = page.eval_on_selector_all(
                    "video", "els => els.map(e => e.src || e.currentSrc).filter(Boolean)"
                )
                for src in current_srcs:
                    if src.startswith("http") and src not in existing_srcs:
                        video_url = src
                        break
                if video_url:
                    break

            # 5. Download the rendered MP4
            if video_url:
                dl = requests.get(video_url, timeout=120)
                dl.raise_for_status()
                with open(out_mp4_path, "wb") as vf:
                    vf.write(dl.content)
                browser.close()
                if os.path.exists(out_mp4_path) and os.path.getsize(out_mp4_path) > 10000:
                    return True, "PixVerse Web UI Automation"
                return False, "Downloaded PixVerse file was empty or invalid."

            browser.close()
            return False, "Timed out waiting for PixVerse video output."

    except Exception as exc:
        return False, f"PixVerse automation error: {str(exc)[:220]}"


# --- 3. Local FFmpeg Keyframe Motion & Transition Engine ---
def render_ffmpeg_motion_video(image_paths, prompt_text, final_mp4_path):
    n = len(image_paths)
    if n == 1:
        cmd = [
            "ffmpeg", "-y",
            "-loop", "1", "-t", "4", "-i", image_paths[0],
            "-vf", (
                "scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,"
                "zoompan=z='min(zoom+0.0008,1.08)':d=96:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps=24,"
                "format=yuv420p"
            ),
            "-c:v", "libx264", "-crf", "20", "-preset", "fast",
            final_mp4_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return

    clip_dur = 1.6
    fade_dur = 0.5

    inputs = []
    filter_parts = []
    for idx, img_p in enumerate(image_paths):
        inputs.extend(["-loop", "1", "-t", str(clip_dur), "-i", img_p])
        zoom_expr = "min(zoom+0.0006,1.05)" if idx % 2 == 0 else "max(1.05-0.0006*on,1.0)"
        frames_cnt = int(clip_dur * 24)
        filter_parts.append(
            f"[{idx}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
            f"pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,setsar=1,"
            f"zoompan=z='{zoom_expr}':d={frames_cnt}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps=24"
            f"[v{idx}]"
        )

    prev_label = "v0"
    for i in range(1, n):
        offset = max(0.1, round(i * (clip_dur - fade_dur), 3))
        out_label = f"xf{i}" if i < n - 1 else "vout"
        filter_parts.append(
            f"[{prev_label}][v{i}]xfade=transition=fade:duration={fade_dur}:offset={offset}[{out_label}]"
        )
        prev_label = out_label

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        final_mp4_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def stitch_clips_ffmpeg(clip_paths, final_mp4_path):
    list_file = os.path.join(VIDEO_DIR, f"concat_{int(time.time() * 1000)}.txt")
    try:
        with open(list_file, "w", encoding="utf-8") as lf:
            for cp in clip_paths:
                safe_p = cp.replace("\\", "/").replace("'", "'\\''")
                lf.write(f"file '{safe_p}'\n")
        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", list_file,
            "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            final_mp4_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        if os.path.exists(list_file):
            os.remove(list_file)


# --- 4. Flask Routes ---
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    rules = load_rag_rules()
    vids = []
    if os.path.exists(VIDEO_DIR):
        files = sorted(
            [f for f in os.listdir(VIDEO_DIR) if f.lower().endswith(".mp4")],
            key=lambda x: os.path.getmtime(os.path.join(VIDEO_DIR, x)),
            reverse=True,
        )
        for fn in files[:10]:
            fp = os.path.join(VIDEO_DIR, fn)
            vids.append({
                "name": fn,
                "url": f"/videos/{fn}",
                "size_kb": round(os.path.getsize(fp) / 1024, 1),
            })
    return jsonify({"ok": True, "rules": rules, "videos": vids})


@app.route("/api/rag/add", methods=["POST"])
def api_rag_add():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    tag = (data.get("tag") or "learned_rule").strip()
    if not text:
        return jsonify({"ok": False, "error": "Rule text required"}), 400
    rules = load_rag_rules()
    new_rule = {"id": f"rule_{int(time.time() * 1000)}", "tag": tag, "text": text}
    rules.append(new_rule)
    save_rag_rules(rules)
    return jsonify({"ok": True, "rule": new_rule, "total": len(rules)})


@app.route("/api/chat", methods=["POST"])
def chat_generate():
    try:
        user_msg = request.form.get("message", "").strip()
        api_url = request.form.get("api_url", "").strip() or os.environ.get("VIDEO_API_URL", "").strip()
        api_key = request.form.get("api_key", "").strip() or os.environ.get("VIDEO_API_KEY", "").strip()
        model_name = request.form.get("model", "").strip() or os.environ.get("VIDEO_MODEL", "").strip()

        if user_msg.lower().startswith("/remember "):
            rule_text = user_msg[10:].strip()
            rules = load_rag_rules()
            rules.append({"id": f"rule_{int(time.time() * 1000)}", "tag": "chat_learned", "text": rule_text})
            save_rag_rules(rules)
            return jsonify({
                "ok": True,
                "mode": "rag_saved",
                "reply": f"Saved new rule to RAG DB ({len(rules)} total rules): \"{rule_text}\"",
            })

        files = request.files.getlist("images")
        saved_paths = []
        batch_id = int(time.time())
        for idx, f in enumerate(files):
            if f and f.filename:
                out_p = os.path.join(UPLOAD_DIR, f"{batch_id}_{idx}_{os.path.basename(f.filename)}")
                f.save(out_p)
                saved_paths.append(out_p)

        if not saved_paths:
            return jsonify({"ok": False, "error": "Please attach 1 or more images from your PC."}), 400

        prompt_goal = user_msg or "Generate smooth natural motion video from the uploaded image(s)."

        t0 = time.time()
        matches = query_rag(prompt_goal, top_k=2)
        rag_ms = round((time.time() - t0) * 1000, 2)

        context_str = " | ".join(
            f"[{r.get('tag', 'rule')}] (score={s:.2f}) {r.get('text', '')}" for s, r in matches
        )
        augmented_prompt = f"{prompt_goal}. Guidance: {context_str}" if context_str else prompt_goal

        vname = f"azure_rag_video_{batch_id}.mp4"
        final_out = os.path.join(VIDEO_DIR, vname)

        cloud_ok = False
        cloud_note = ""
        if api_url or api_key or model_name or os.path.exists(PROFILE_DIR):
            if len(saved_paths) >= 3:
                seg_paths = []
                total_segs = len(saved_paths) - 1
                all_ok = True
                for i in range(total_segs):
                    seg_out = os.path.join(VIDEO_DIR, f"seg_{batch_id}_{i}.mp4")
                    ok, msg = try_cloud_video_api(
                        api_url, api_key, model_name,
                        f"{augmented_prompt} (Segment {i+1}/{total_segs})",
                        saved_paths[i], seg_out, duration=5
                    )
                    if not ok:
                        all_ok = False
                        cloud_note = msg
                        break
                    seg_paths.append(seg_out)
                if all_ok and seg_paths:
                    stitch_clips_ffmpeg(seg_paths, final_out)
                    cloud_ok = True
            else:
                cloud_ok, cloud_note = try_cloud_video_api(
                    api_url, api_key, model_name, augmented_prompt,
                    saved_paths[0], final_out, duration=5
                )

        engine_used = "PixVerse Web UI + FFmpeg"
        if not cloud_ok:
            render_ffmpeg_motion_video(saved_paths, augmented_prompt, final_out)
            engine_used = (
                f"FFmpeg Multi-Keyframe Engine ({len(saved_paths)} frames ➔ {max(1, len(saved_paths)-1)} segment(s))"
                + (f" [PixVerse fallback: {cloud_note}]" if cloud_note else "")
            )

        return jsonify({
            "ok": True,
            "mode": "video_generated",
            "rag_ms": rag_ms,
            "top_score": round(matches[0][0], 3) if matches else 0.0,
            "retrieved_context": context_str,
            "augmented_prompt": augmented_prompt,
            "video_url": f"/videos/{vname}",
            "reply": f"Video rendered successfully using {engine_used}.",
        })

    except Exception as exc:
        return jsonify({"ok": False, "error": f"Server error: {str(exc)}"}), 500


@app.route("/videos/<filename>")
def serve_video(filename):
    return send_from_directory(VIDEO_DIR, os.path.basename(filename))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)