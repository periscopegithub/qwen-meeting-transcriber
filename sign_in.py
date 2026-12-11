"""Accept a Hugging Face token privately in a local console, never in chat."""
import getpass
import json
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "https://huggingface.co/pyannote/speaker-diarization-community-1"

def main():
    print("1. Sign into Hugging Face and accept the model's access conditions:")
    print(MODEL)
    print("2. Create a READ token with access to the approved gated model:")
    print("https://huggingface.co/settings/tokens")
    print("3. Paste the token below. It will be hidden and stored only in this setup folder.")
    token = getpass.getpass("Hugging Face token (hidden): ").strip()
    if not token:
        raise SystemExit("No token entered; nothing changed.")
    headers = {"Authorization": "Bearer " + token}
    for url, label in [
        ("https://huggingface.co/api/whoami-v2", "login"),
        (MODEL + "/resolve/main/config.yaml", "Community-1 access"),
    ]:
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()
        except urllib.error.HTTPError as error:
            if label == "login":
                raise SystemExit("Login rejected. Create a valid read token and try again.") from None
            raise SystemExit("Model access rejected. Accept the model conditions and allow gated-model access on the token, then try again.") from None
        except (OSError, TimeoutError):
            raise SystemExit("Could not reach Hugging Face. Check your connection and try again.") from None
        print(label + ": OK")
    token_path = ROOT / "runtime" / "huggingface" / "token"
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(token, encoding="utf-8")
    print("Login saved. Close this window, then run Download-Models.cmd.")

if __name__ == "__main__":
    main()
