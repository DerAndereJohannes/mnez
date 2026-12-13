"""Heartbeats, pulses, blinks and saccades in the channels next to the EEG."""

from .signals import PhysioSignals, read_physio

__all__ = ["PhysioSignals", "read_physio"]
