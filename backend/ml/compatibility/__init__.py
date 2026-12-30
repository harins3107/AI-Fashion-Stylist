"""
Strengthened Outfit Compatibility Intelligence (`backend/ml/compatibility`).

Extends the existing 7-dimensional deterministic compatibility engine with:
- Whole-outfit compatibility graphs (multi-item interactions, weakest-link penalties,
  pattern/colour/metal balance, accessory lift checks)
- Colour temperature, triadic/analogous/complementary/monochrome harmony & washout guards
- Silhouette, proportion, layering & neckline-jewellery interactions
- Fabric, texture & seasonal/formality compatibility with uncertainty dampening
- Deep Indian ethnic & intentional Indo-Western fusion fashion intelligence
- Separate Outfit Compatibility, Occasion Suitability & Personal Preference scores
- Diversity-aware MMR ranking and confidence-aware missing-attribute handling

Never overrides deterministic hard constraints (budget, stock, URL, category, exclusions).
"""
