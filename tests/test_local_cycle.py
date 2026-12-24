"""Synthetic onboard controls. No simulation or claims about sensor accuracy."""

from dataclasses import replace

import numpy as np
import pytest

from hma.extraction.feedback import Load
from hma.local_cycle.evidence import (
    LIMIT,
    LOSS,
    Receiver,
    Sample,
    Transfer,
    deposit,
    feedback,
    potential,
)
from hma.world.memory import CURRENT, DISTURBED, UNKNOWN

ZONE = Receiver(2.0, 4.0, 1.35)
LOAD, EMPTY = Load(230, 40), Load(0, 40)
CUT = dict(status="measurable", requested_m3=0.5, residual_m3=0.35, uncertainty_m3=0.05)
GAIN = dict(status="measurable", gain_m3=0.12, uncertainty_m3=0.04, unmatched_m3=0.0)


def chain():
    contact = Sample(1, (4.0, -0.5, 0), 0.0, 2.2, True)
    lifted = Sample(2, (3.4, -0.5, 1.7), 1.0, 2.9, False, source=LOAD)
    transit = Sample(3, (3.0, 1.0, 1.7), 1.0, 2.9, False)
    arrival = Sample(4, (2.0, 3.0, 1.7), 1.0, 2.9, False, destination=LOAD)
    release = Sample(5, (2.0, 4.0, 1.6), 1.0, 1.6, False)
    after = replace(arrival, tick=6, destination=EMPTY)
    return [contact, lifted, transit, arrival, release, after]


def inspect(samples, cut=CUT, gain=GAIN):
    transfer = Transfer(ZONE)
    for sample in samples:
        transfer.observe(sample)
    transfer.inspect(excavation=cut, gain=gain)
    return transfer


def test_transfer_capped_by_both_net_changes_and_only_paid_once():
    transfer = inspect(chain())
    result = transfer.result()
    assert result["dig_m3"] == pytest.approx(0.10)
    assert result["transfer_m3"] == pytest.approx(0.08)
    assert result["value"] == pytest.approx(0.16)
    transfer.inspect(excavation=CUT, gain=GAIN)
    assert transfer.result()["value"] == result["value"]
    transfer.inspect(gain=dict(GAIN, gain_m3=0.4))
    assert transfer.result()["value"] == pytest.approx(0.20)
    transfer.inspect(excavation=dict(CUT, residual_m3=0.5))
    assert transfer.result()["value"] == 0
    transfer.inspect(excavation=dict(CUT, status="limit"))
    assert transfer.result()["value"] == -LIMIT


@pytest.mark.parametrize("case", [
    "noop", "empty", "no_contact", "unrelated", "boundary_push", "spill", "wrong_pile",
    "occluded", "interrupted", "missing_motion", "uncertain", "still_loaded", "no_release",
])
def test_two_changes_are_insufficient_without_a_supported_transfer(case):
    samples = chain()
    gain = GAIN
    if case == "noop":
        samples = []
    elif case == "empty":
        samples[1] = replace(samples[1], source=EMPTY)
    elif case == "no_contact":
        samples[0] = replace(samples[0], contact=False)
    elif case == "unrelated":
        samples[3] = replace(samples[3], destination=None)
    elif case == "boundary_push":
        samples[4] = replace(samples[4], low=0.01)
    elif case == "spill":
        samples[2] = replace(samples[2], pitch=1.5)
    elif case == "wrong_pile":
        samples[4] = replace(samples[4], lip=(4.0, 3.0, 1.6))
    elif case == "occluded":
        gain = dict(GAIN, status="insufficient_view")
    elif case == "interrupted":
        samples[2] = replace(samples[2], low=0.2)
    elif case == "missing_motion":
        del samples[2]
    elif case == "uncertain":
        samples[3] = replace(samples[3], destination=Load(120, 130))
    elif case == "still_loaded":
        samples[5] = replace(samples[5], destination=LOAD)
    elif case == "no_release":
        samples[4] = replace(samples[4], pitch=2.9)
    result = inspect(samples, gain=gain).result()
    assert result["transfer_m3"] == 0
    assert result["value"] <= 0


def test_lift_diagnosis_survives_loss_and_no_dump():
    samples = chain()
    assert inspect(samples[:2], gain=None).result()["lift_confirmed"]
    samples[3] = replace(samples[3], destination=EMPTY)
    result = inspect(samples).result()
    assert result["lift_confirmed"] and result["value"] == -LOSS


def test_retry_invalidates_earlier_lift_and_small_finish_has_no_mass_threshold():
    samples = chain()
    retry = replace(samples[0], tick=3)
    transfer = inspect(samples[:2] + [retry])
    assert not transfer.result()["lift_confirmed"]
    small = dict(CUT, requested_m3=0.005, residual_m3=0.002, uncertainty_m3=0.002)
    assert inspect(samples, small).result()["value"] == pytest.approx(0.2)
    hidden = dict(small, status="insufficient_view")
    assert inspect(samples, hidden).result()["value"] == 0


def test_post_dump_recontact_or_inconsistent_load_revokes_evidence():
    samples = chain()
    transfer = inspect(samples)
    transfer.observe(replace(samples[-1], tick=7, destination=LOAD))
    assert transfer.result()["transfer_m3"] == 0
    transfer = inspect(samples)
    transfer.observe(replace(samples[0], tick=7))
    assert transfer.result()["transfer_m3"] == 0


def test_gain_distant_from_release_cannot_supply_transfer():
    a, b = terrain(1), terrain(3)
    area = ZONE.regions()[0]
    b["height"][area & (np.indices(area.shape)[0] > 255)] = 0.18
    assert deposit(ZONE, a, b, 1, 2, 3, 0.05, (2.9, 4.0, 1.6))["status"] == "measurable"
    assert deposit(ZONE, a, b, 1, 2, 3, 0.05, (1.1, 4.0, 1.6))["status"] == "unresolved"


def test_repeated_approaches_and_reversals_have_no_return():
    values = [potential(1, False), potential(0, True), potential(2, False)] * 10
    rewards = [feedback(a, b, None) for a, b in zip([0] + values[:-1], values, strict=True)]
    assert sum(rewards) + feedback(values[-1], 0, 0) == pytest.approx(0)
    assert sum(rewards) + feedback(values[-1], 0, 0.1) == pytest.approx(0.1)


def terrain(t):
    return {k: np.full((400, 400), x) for k, x in (
        ("height", 0.0), ("variance", 0.0001), ("sigma", 0.01),
        ("state", CURRENT), ("seen_s", float(t)),
    )}


@pytest.mark.parametrize("case", [
    "valid", "stale", "withheld", "disturbed", "unknown", "no_before", "premature",
    "misaligned", "redistributed", "wrong_area",
])
def test_destination_needs_paired_aligned_recent_coverage(case):
    a, b = terrain(1), terrain(3)
    area, border, ring = ZONE.regions()
    b["height"][area] = 0.12
    if case == "stale":
        b["seen_s"][area] = 1.9
    elif case == "withheld":
        b["seen_s"][ring] = np.nan
    elif case == "disturbed":
        b["state"][area] = DISTURBED
    elif case == "unknown":
        b["state"][area] = UNKNOWN
    elif case == "no_before":
        a["state"][area] = UNKNOWN
    elif case == "premature":
        b["seen_s"][area] = 2
    elif case == "misaligned":
        b["height"][ring] = 0.031
    elif case == "redistributed":
        b["height"][area & (np.indices(area.shape)[0] < 240)] = -0.12
    elif case == "wrong_area":
        b["height"][border] = 0.25
    result = deposit(ZONE, a, b, 1, 2, 3, 0.05, (2.0, 4.0, 1.6))
    if case == "valid":
        assert result["status"] == "measurable"
    elif case == "wrong_area":
        assert result["status"] == "limit"
    else:
        assert result["status"] in ("insufficient_view", "unresolved")
