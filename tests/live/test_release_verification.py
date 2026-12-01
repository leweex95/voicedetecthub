"""Opt-in live release verification scenarios."""

import os

import pytest

pytestmark = pytest.mark.live


def test_live_release_verification_placeholder():
    if os.getenv("VDH_LIVE") != "1":
        pytest.skip("set VDH_LIVE=1 to run live release verification")
    pytest.skip("live recovery and cancellation scenarios require an authorized Kaggle account")
