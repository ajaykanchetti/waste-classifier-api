"""
waste_info.py
Contains educational recycling metadata, bin colors, disposal instructions,
and environmental tips for each classification label.
"""

WASTE_METADATA = {
    "cardboard": {
        "display_name": "Cardboard",
        "category": "Recyclable",
        "bin_color": "Blue / Paper Bin",
        "color_hex": "#3b82f6",
        "icon": "📦",
        "instructions": [
            "Empty and flatten all cardboard boxes to save space.",
            "Remove heavy packing tape, plastic wrapping, or bubble wrap.",
            "Keep dry! Wet or grease-stained cardboard (e.g. pizza boxes) cannot be recycled."
        ],
        "eco_tip": "Recycling 1 ton of cardboard saves 17 trees, 7,000 gallons of water, and 4,000 kWh of electricity!"
    },
    "glass": {
        "display_name": "Glass",
        "category": "Recyclable",
        "bin_color": "Teal / Glass Bin",
        "color_hex": "#14b8a6",
        "icon": "🍾",
        "instructions": [
            "Rinse out food or liquid contents cleanly.",
            "Remove metal lids or plastic screw caps and recycle them separately.",
            "Do NOT include window glass, mirrors, ceramics, or lightbulbs in standard glass bins."
        ],
        "eco_tip": "Glass is 100% infinitely recyclable without loss of quality or purity."
    },
    "metal": {
        "display_name": "Metal / Aluminum",
        "category": "Recyclable",
        "bin_color": "Grey / Metal Bin",
        "color_hex": "#64748b",
        "icon": "🥫",
        "instructions": [
            "Rinse food tins and soda cans thoroughly.",
            "Crush aluminum cans if possible to optimize space.",
            "Clean aluminum foil can be rolled into a ball before placing in the metal bin."
        ],
        "eco_tip": "Recycling aluminum requires 95% less energy than producing brand-new metal from raw ore."
    },
    "paper": {
        "display_name": "Paper",
        "category": "Recyclable",
        "bin_color": "Blue Bin",
        "color_hex": "#0284c7",
        "icon": "📄",
        "instructions": [
            "Ensure paper is dry and clean.",
            "Shredded paper, newspapers, magazines, and office paper are acceptable.",
            "Avoid paper contaminated with food, oil, wax coatings, or foil lining."
        ],
        "eco_tip": "Recycling paper reduces greenhouse gas emissions and conserves valuable forest ecosystems."
    },
    "plastic": {
        "display_name": "Plastic",
        "category": "Recyclable",
        "bin_color": "Yellow / Plastic Bin",
        "color_hex": "#eab308",
        "icon": "🧴",
        "instructions": [
            "Empty liquids and rinse container completely.",
            "Check for recycling symbol (#1 PET, #2 HDPE are widely accepted).",
            "Screw caps back onto bottles before putting them into the bin."
        ],
        "eco_tip": "Plastic can take up to 500 years to decompose in landfills; proper recycling prevents ocean pollution."
    },
    "trash": {
        "display_name": "General Waste / Residual",
        "category": "Non-Recyclable",
        "bin_color": "Black / Landfill Bin",
        "color_hex": "#ef4444",
        "icon": "🗑️",
        "instructions": [
            "This item is non-recyclable or too contaminated for standard recycling.",
            "Place securely in the general waste / landfill bin.",
            "Consider reusable alternatives for future purchases to reduce waste generation."
        ],
        "eco_tip": "Reducing single-use items is the best way to minimize general landfill waste."
    }
}


def get_waste_info(class_name: str):
    """Retrieve detailed recycling metadata for a given class label."""
    return WASTE_METADATA.get(
        class_name.lower(),
        {
            "display_name": class_name.capitalize(),
            "category": "General Waste",
            "bin_color": "Standard Waste Bin",
            "color_hex": "#6b7280",
            "icon": "♻️",
            "instructions": ["Dispose of responsibly according to local municipality waste guidelines."],
            "eco_tip": "Always practice Reduce, Reuse, and Recycle!"
        }
    )
