#!/bin/bash
# install_scispacy.sh
# Run AFTER poetry install — scispaCy model cannot be installed via poetry
# because it is not a standard PyPI package.
# Run from medresearch-rag project root with poetry shell active.
#
# Usage:
#   poetry shell
#   bash install_scispacy.sh

set -e

echo "Installing scispaCy and medical NLP model..."

# Activate poetry environment if not already active
if [ -z "$VIRTUAL_ENV" ]; then
  echo "⚠ Run 'poetry shell' first, then re-run this script"
  exit 1
fi

# Install scispaCy base library
pip install scispacy==0.5.3

# Install small medical NER model (~100MB)
# en_core_sci_sm: covers DISEASE, CHEMICAL, GENE, SPECIES entities
pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz

# Verify installation
python -c "
import spacy
nlp = spacy.load('en_core_sci_sm')
doc = nlp('Metformin is used to treat Type 2 Diabetes Mellitus.')
print('✓ scispaCy loaded successfully')
print('Entities found:')
for ent in doc.ents:
    print(f'  {ent.text} → {ent.label_}')
"

echo ""
echo "✓ scispaCy installation complete"
echo ""
echo "Note: If you need the larger model for better accuracy:"
echo "  pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.3/en_core_sci_lg-0.5.3.tar.gz"
echo "  (~900MB — not needed for development, consider for production)"
