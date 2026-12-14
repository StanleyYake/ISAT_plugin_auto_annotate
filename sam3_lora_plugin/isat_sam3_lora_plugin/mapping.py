"""Training-aligned defaults; categories are intentionally not renamed."""
DEFAULT_PROMPTS = [
    ("BMS", "black rectangular battery management module"),
    ("fastner", "silver fastener securing a battery management module or mounting bracket"),
    ("fastner_1", "head of a long fixing fastener on a battery pack mounting rail"),
    ("fastener_2", "nut on a threaded stud at a battery terminal plate"),
    ("structuralparts", "narrow perforated metal rail around a battery pack"),
    ("structuralparts_1", "wide perforated metal rail supporting battery management modules"),
    ("copperbar", "small L-shaped insulated battery busbar"),
    ("copperbar_1", "large insulated battery busbar"),
    ("Battery Pack", "Battery Pack"),
    ("Clip", "Clip"),
    ("Cap", "Cap"),
]


def validate_mapping(rows):
    """Return normalized selected entries, rejecting ambiguous labels."""
    result, seen = [], set()
    for category, prompt in rows:
        category, prompt = category.strip(), prompt.strip()
        if not category or not prompt:
            raise ValueError("类别名和提示词均不能为空")
        if category == "__background__" or category.casefold() in seen:
            raise ValueError("类别名重复或属于背景: " + category)
        seen.add(category.casefold())
        result.append({"category": category, "prompt": prompt})
    if not result:
        raise ValueError("至少选择一个类别")
    return result
