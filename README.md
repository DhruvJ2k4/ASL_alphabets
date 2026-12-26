# The anatomy of a signed letter

<a href="https://dhruvj2k4.github.io/#print-letters"><img align="right" width="143" src=".github/readme/letters.png" alt="A V traced with 21 hand landmarks"></a>

**Which finger changes V to W?** Extend the ring finger and compare the two sets of landmarks. [See the hand rule](https://dhruvj2k4.github.io/#print-letters).

<br clear="right">

![Hand landmarks for V, W, L and Y with extended fingers highlighted](.github/readme/how.svg)

**[Fold a finger in the browser](https://dhruvj2k4.github.io/lab/#signs)** · [Read the decision rules](app.py)

MediaPipe estimates 21 landmarks. I wrote a rule-based classifier that uses the geometry of a single hand to distinguish 24 static letters in American Sign Language. A V and a W differ by a single extended finger.

## Reading the landmarks

In `classify_from_poslist`, each finger gets a value for its orientation. An extended finger scores 1, a folded one 0, with intermediate states for other positions. The thumb position and distances between points help distinguish similar shapes.

The demo lets you change a simplified hand. The server takes camera images. In both cases, the useful question is which landmark moved and how it changed the decision.

## Webcam setup

It needs Python 3.10.

```bash
git clone https://github.com/DhruvJ2k4/ASL_alphabets.git
cd ASL_alphabets
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:socket_app --host 127.0.0.1 --port 8000
```

| Do this | You should see |
|---|---|
| Open `localhost:8000/healthz` | A short "ok" message |
| In a second terminal, run `python client_smoke.py` | Your webcam opens, and the letter it sees is printed as you sign. Press `q` to stop |

There's a [`Dockerfile`](Dockerfile) too. Any app can use the server: send a `frame` event with a picture over Socket.IO, and it answers with the letter.

## Reading the output

A score of 1 means a rule matched. A score of 0 means none did. These are discrete indicators, not probabilities. The rules expect one hand facing the camera. J and Z involve motion, and recognition rates across camera angles and signers have not been established.

The [word classifier](https://github.com/DhruvJ2k4/ASL_liveWordsRecognition_webSockets) takes a different approach by examining ten frames together.
