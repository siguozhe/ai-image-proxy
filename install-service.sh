#!/bin/bash
# AI Image Proxy Service Installer
# Installs and enables the systemd user service for auto-start

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="ai-image-proxy"
SERVICE_FILE="${SCRIPT_DIR}/${SERVICE_NAME}.service"
SYSTEMD_DIR="${HOME}/.config/systemd/user"
ENV_DIR="${HOME}/.config/environment.d"
ENV_FILE="${ENV_DIR}/${SERVICE_NAME}.conf"

echo "=== AI Image Proxy Service Installer ==="
echo

# Check service file exists
if [[ ! -f "$SERVICE_FILE" ]]; then
    echo "ERROR: Service file not found: $SERVICE_FILE"
    exit 1
fi

# Create systemd user directory
mkdir -p "$SYSTEMD_DIR"
mkdir -p "$ENV_DIR"

# Copy service file
echo "Installing service file..."
cp "$SERVICE_FILE" "${SYSTEMD_DIR}/${SERVICE_NAME}.service"

# Check if environment file exists
if [[ ! -f "$ENV_FILE" ]]; then
    echo
    echo "WARNING: Environment file not found: $ENV_FILE"
    echo "Creating template..."
    cat > "$ENV_FILE" << 'EOF'
# AI Image Proxy Environment Variables
# Uncomment and set your API keys:

# DASHSCOPE_API_KEY=your_dashscope_api_key_here
# ARK_API_KEY=your_volcengine_ark_api_key_here
EOF
    echo "Created: $ENV_FILE"
    echo "Please edit this file and add your API keys!"
fi

# Reload systemd daemon
echo "Reloading systemd daemon..."
systemctl --user daemon-reload

# Enable service for auto-start
echo "Enabling service for auto-start..."
systemctl --user enable "$SERVICE_NAME"

echo
echo "=== Installation Complete ==="
echo
echo "Service installed: ${SERVICE_NAME}"
echo "Auto-start enabled: YES"
echo
echo "Next steps:"
echo "1. Edit ${ENV_FILE} and add your API keys"
echo "2. Start the service now:"
echo "   systemctl --user start ${SERVICE_NAME}"
echo "3. Check status:"
echo "   systemctl --user status ${SERVICE_NAME}"
echo "4. View logs:"
echo "   journalctl --user -u ${SERVICE_NAME} -f"
