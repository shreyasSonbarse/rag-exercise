#!/bin/bash

SETTINGS_FILE="./.vscode/settings.json"

mkdir -p .vscode
rm -f $SETTINGS_FILE

if [ ! -f "$SETTINGS_FILE" ]; then
    touch $SETTINGS_FILE

    PYTHON_PATH=$(poetry env info -p)

    echo "{" >> $SETTINGS_FILE
    echo "  \"python.defaultInterpreterPath\": \"$PYTHON_PATH/bin/python\"" >> $SETTINGS_FILE
    echo "}" >> $SETTINGS_FILE
fi