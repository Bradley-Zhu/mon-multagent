"""Evaluation helpers for monitoring experiments."""


def detection_metrics(alarm_index, tau, n1):
    if alarm_index is None:
        return {
            "alarm_index": None,
            "detected": False,
            "false_alarm": False,
            "detection_delay": None,
        }
    false_alarm = int(alarm_index) < int(tau)
    return {
        "alarm_index": int(alarm_index),
        "detected": not false_alarm,
        "false_alarm": false_alarm,
        "detection_delay": None if false_alarm else int(alarm_index) - int(tau),
    }


def localization_hit(region, affected_region):
    if not affected_region:
        return None
    return bool(set(region) & set(affected_region))


def jaccard_similarity(region, affected_region):
    if not affected_region:
        return None
    left = set(region)
    right = set(affected_region)
    union = left | right
    if not union:
        return None
    return float(len(left & right)) / float(len(union))
