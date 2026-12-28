"""Shows what a new helper PC asks for at its first start."""
import json
import socket

from worker import LAB

settings = json.loads((LAB / "hub.json").read_text())
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    s.connect(("192.0.2.1", 9))  # sends nothing; only asks Windows which address this PC uses
    address = s.getsockname()[0]
print(f"Address of the main PC:  {address}, {socket.gethostname()}")
print(f"Key:                     {settings['key']}")
if settings["listen"] == "127.0.0.1":
    print("\nOther PCs cannot join yet: this training is still closed to the network.")
