# webcam_agent

Talk (or type) a goal like "move the brick to the other platform". Each step the agent saves a webcam frame, asks a Kiro Crew agent for the next arm commands (JSON), validates them against joint limits, and runs them. It repeats until the agent says `done` or `--max-steps` is reached.

```
mic/keyboard -> Listener -> run_goal -> CrewBrain (kiro-cli headless by default, or Kiro Crew gateway; reads the frame)
                               |-> ArmBackend: FifoArmBackend -> scripts/arm_daemon.py -> hub
                                               DryRunArm (default; logs only)
```

Setup:
```
pip install -r requirements-agent.txt
# default brain: kiro-cli, logged in (`kiro-cli login`) or with KIRO_API_KEY set (run `kiro-cli logout` first, a stored login wins)
# optional --brain crew: git clone https://github.com/kirodotdev/KiroCrew && pip install -e KiroCrew/packages/kirocrew-client-py
```
Run:
```
python -m webcam_agent --goal "move the brick to the other platform"          # dry run, no hardware
python -m webcam_agent --input voice                                          # AWS Transcribe push-to-talk
python -m webcam_agent --arm fifo --input voice                               # real arm; start scripts/arm_daemon.py first
```
`--arm fifo` is opt-in. The daemon owns the webcam, so frames come from its `snap` command. Voice uses the standard AWS credential chain.

Tests/type check: `python -m pytest tests/test_webcam_agent.py` and `python -m mypy --strict webcam_agent --ignore-missing-imports`.

Not verified: that headless `kiro-cli` reads the JPEG via `read_file` (kiro-cli was not installed where this was written), the exact shape of the gateway's `/api/chat` response (`reply_text` tries common keys), live Transcribe streaming, and any real-arm run.
