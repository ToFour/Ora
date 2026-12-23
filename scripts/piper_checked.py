"""Run PiPER with tabletop, inter-arm and progress checks enabled."""

from scripts.piper_infer import main

if __name__ == "__main__":
    main(supervised=True)
