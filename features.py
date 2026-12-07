COUNTS = ["Seconds of Use", "Frequency of use", "Distinct Called Numbers"]
RATIOS = ["sec_per_call", "sms_per_call", "sec_per_month", "numbers_per_call"]
OTHER = ["Call Failure", "Subscription Length", "Charge Amount", "Age", "Customer Value"]
INPUT_COLUMNS = [
    "Call Failure", "Complains", "Subscription Length", "Charge Amount", "Seconds of Use",
    "Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Tariff Plan", "Status",
    "Age", "Customer Value",
]


def add_ratios(d):
    d = d.copy()
    d["sec_per_call"] = d["Seconds of Use"] / (d["Frequency of use"] + 1)
    d["sms_per_call"] = d["Frequency of SMS"] / (d["Frequency of use"] + 1)
    d["sec_per_month"] = d["Seconds of Use"] / (d["Subscription Length"] + 1)
    d["numbers_per_call"] = d["Distinct Called Numbers"] / (d["Frequency of use"] + 1)
    return d
