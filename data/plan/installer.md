# Project Purpose

I want to write an install.sh that will install this repo on a Linux Server, like a Raspberry Pi

After the installer has been pushed to this repo, it should be invocable via:
bash <(curl -s https://raw.githubusercontent.com/KenHuffman/kingdomino-scorer/refs/heads/main/install.sh)

It should:
- Check that Python is installed, but **not** install it if it isn't
- It should install into a "kingdomino-scorer" subdirectory of the current directory
- Create a Python virtual environment so it doesn't affect other Python programs on the server
- Should pip install the required modules in requirements.txt into the virtual environment
- It should create a run.sh that runs web_score_kingdom.py
- It should **not** install anything as service
-
