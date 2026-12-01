#!/usr/bin/env python3
"""Run DermaScan locally:  python run.py   (or: flask --app run run)"""

from dotenv import load_dotenv

load_dotenv()

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    # debug stays OFF by default - the Werkzeug debugger is a code
    # execution console and must never face a network. Turn it on
    # only via FLASK_DEBUG=1 on your own machine while developing.
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port,
            debug=os.environ.get("FLASK_DEBUG") == "1")
