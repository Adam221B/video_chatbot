import os
from playwright.sync_api import sync_playwright

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
PROFILE_DIR = os.path.join(BASE_DIR, "pixverse_profile")


def main():
    os.makedirs(PROFILE_DIR, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            channel="msedge",
            headless=False,
            ignore_default_args=["--enable-automation", "--no-sandbox"],
            args=["--disable-blink-features=AutomationControlled"],
            viewport={"width": 1280, "height": 800},
        )
        page = browser.pages[0] if browser.pages else browser.new_page()
        page.goto("https://app.pixverse.ai", wait_until="domcontentloaded")

        print("\n1. Open වුණ Edge window එකේ 'Log In' click කරලා දැන් හදපු account එකට log in වෙන්න.")
        print("2. Dashboard / Create page එක load වුණාම terminal එකේ ENTER ඔබන්න...\n")
        input()

        browser.close()
        print("Session saved successfully!")


if __name__ == "__main__":
    main()