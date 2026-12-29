# phys_engine

A little concurrent project with a university course, intended to create a basic, modular physics and statistical
simulation engine. Have a look at some of the "experiments" to see what I've been able to get it to do.
Or, build your own!

## Set up

You'll need Python 3.11 or newer (3.13 is a safe pick). From this folder:

```sh
python3 -m venv .venv             # Windows: py -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Then run anything in `experiments/examples`, for instance:

```sh
python experiments/examples/harmonic_oscillator.py
```
