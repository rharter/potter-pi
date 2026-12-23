"""
Main file for detecting, classifying, and casting spells.

Usage
-----
python main.py [<video_source>]
"""

import os
import sys

from dotenv import load_dotenv

from hass.client import HassClient, FakeHassClient
from hass.triggers import triggers as hass_triggers
from magic.caster import Spellcaster
from magic.classifier import SpellClassifier, NoOpSpellClassifier
from magic.detector import SpellDetector

load_dotenv()

# Home Assistant
if os.getenv('HASS_BASE_URL') and os.getenv('HASS_API_TOKEN'):
    hass_client = HassClient(os.getenv('HASS_BASE_URL'), os.getenv('HASS_API_TOKEN'))
else:
    hass_client = FakeHassClient()

# Spell Detection

try:
    video_src = sys.argv[1]
except:
    if os.getenv('STREAM_URL'):
        video_src = os.getenv('STREAM_URL')
    else:
        video_src = 0

# if os.path.exists('models/spell_detector_model.h5'):
spell_classifier = SpellClassifier(
    'models/spell_detector_model.h5',
    'models/spell_detector_classes.json'
)
# else:
#     spell_classifier = NoOpSpellClassifier()

spellcaster = Spellcaster(hass_client, hass_triggers)

SpellDetector(video_src, spell_classifier, spellcaster).run(is_remove_background_enabled=True)
