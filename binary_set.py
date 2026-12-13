"""Single source of truth for the two-tone benchmark and its inverse pairs."""
from pathlib import Path

BASE=Path(__file__).resolve().parent/'original'/'binary'
SQUARE=('Koi','Hare','Arcade','Cat','Blocks','Bloom')
WIDE=('Sail','Rail')
TALL=('Rocket','Jelly','Hourglass')
GENERATED=SQUARE+WIDE+TALL
DOWNLOADED=('BadApple','Countdown','Dance')
FILMS=GENERATED+DOWNLOADED

def source(name,inv=False):
    if name not in FILMS:
        raise ValueError(name)
    return BASE/('inverted' if inv else 'normal')/(name+('_inverted' if inv else '')+'.mp4')

