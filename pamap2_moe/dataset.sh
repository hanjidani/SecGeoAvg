#!/bin/bash

URL="https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"
ZIP_PATH="pamap2_dataset.zip"
EXTRACTED_DIR="PAMAP2_Dataset"
INNER_ZIP="PAMAP2_Dataset.zip"
FINAL_DIR="PAMAP2_Dataset_Final"

# Step 1: Download and extract outer ZIP
if [ ! -d "$EXTRACTED_DIR" ]; then
    echo "⬇ Downloading outer PAMAP2 dataset ZIP..."
    wget -O "$ZIP_PATH" "$URL"

    echo "📦 Extracting outer ZIP..."
    unzip "$ZIP_PATH" -d "$EXTRACTED_DIR"
else
    echo "✅ Outer dataset already extracted at: $EXTRACTED_DIR"
fi

# Step 2: Extract inner ZIP if it exists
if [ -f "$EXTRACTED_DIR/$INNER_ZIP" ]; then
    echo "📂 Found inner ZIP: $INNER_ZIP"
    echo "📦 Extracting inner ZIP..."
    unzip "$EXTRACTED_DIR/$INNER_ZIP" -d "$FINAL_DIR"
    echo "✅ Inner ZIP extracted to: $FINAL_DIR"
else
    echo "⚠️ No inner ZIP found at: $EXTRACTED_DIR/$INNER_ZIP"
fi
