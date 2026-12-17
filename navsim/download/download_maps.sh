#!/bin/bash
# Download the nuPlan maps into $OPENSCENE_DATA_ROOT (see env.sh.example).

DEST="${OPENSCENE_DATA_ROOT:?Run 'source env.sh' first (copy it from env.sh.example)}"

# 1. Create the destination directory
mkdir -p "$DEST"

# 2. Download the maps
wget https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip -P "$DEST"

# 3. Unzip the maps
unzip "$DEST/nuplan-maps-v1.1.zip" -d "$DEST"

# 4. Remove the zip file to save space
rm "$DEST/nuplan-maps-v1.1.zip"

# 5. Rename the extracted folder (Changed from v1.1 to v1.0 based on your logs)
if [ -d "$DEST/nuplan-maps-v1.0" ]; then
    mv "$DEST/nuplan-maps-v1.0" "$DEST/maps"
    echo "Success: Maps moved to $DEST/maps"
else
    echo "Error: Directory $DEST/nuplan-maps-v1.0 not found."
fi
