"""Self-hosted fonts, shared by every page and the Home animation."""

# Barlow and Barlow Semi Condensed (SIL Open Font License, static/fonts/OFL.txt), served by the app
# itself so no visitor's browser contacts Google (SECURITY_REVIEW S31).
FONT_FILES = {
    ("Barlow", 400): "Barlow-Regular.ttf",
    ("Barlow", 500): "Barlow-Medium.ttf",
    ("Barlow", 600): "Barlow-SemiBold.ttf",
    ("Barlow", 700): "Barlow-Bold.ttf",
    ("Barlow Semi Condensed", 400): "BarlowSemiCondensed-Regular.ttf",
    ("Barlow Semi Condensed", 500): "BarlowSemiCondensed-Medium.ttf",
    ("Barlow Semi Condensed", 600): "BarlowSemiCondensed-SemiBold.ttf",
}
FONT_FACES = "\n".join(
    f'@font-face {{ font-family: "{family}"; font-weight: {weight}; font-style: normal; '
    f'font-display: swap; src: url("/app/static/fonts/{file}") format("truetype"); }}'
    for (family, weight), file in FONT_FILES.items()
)
