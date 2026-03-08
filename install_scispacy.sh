#!/bin/bash
# install_scispacy.sh
# Run AFTER poetry install — scispaCy model cannot be installed via poetry
# because it is not a standard PyPI package.
#
# Usage (from medresearch-rag project root):
#   bash install_scispacy.sh

set -e

echo "Installing scispaCy medical NLP model..."

# Install small medical NER model (~100MB)
# en_core_sci_sm v0.5.4 — matches scispacy==0.5.4 in pyproject.toml
# Note: bucket is ai2-s2-scispacy (not ai2-s3-scispacy)
poetry run pip install \
  https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz

# Verify installation
poetry run python -c "
import spacy
nlp = spacy.load('en_core_sci_sm')
doc = nlp('Metformin is used to treat Type 2 Diabetes Mellitus.')
print('✓ scispaCy loaded successfully')
print('Entities found:')
for ent in doc.ents:
    print(f'  {ent.text} -> {ent.label_}')
"

echo ""
echo "✓ scispaCy installation complete"
