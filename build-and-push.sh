#!/bin/bash
# Build and push rag to private DockerHub with multi-platform support
set -e

# Configuration
DOCKERHUB_USERNAME="andymendez"
IMAGE_NAME="rag"
VERSION="latest"

# Full image name
IMAGE="${DOCKERHUB_USERNAME}/${IMAGE_NAME}:${VERSION}"

echo "🐳 Building multi-platform Docker image: ${IMAGE}"
echo "   Platforms: linux/amd64, linux/arm64"
echo ""

# Login to DockerHub (if not already logged in)
echo "🔐 Logging into DockerHub..."
docker login

echo ""
echo "📦 Creating buildx builder..."
docker buildx create --use --name rag-builder 2>/dev/null || docker buildx use rag-builder

echo ""
echo "🔨 Building and pushing for multiple platforms..."
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t ${IMAGE} \
  --push \
  .

echo ""
echo "🎉 Done! Multi-platform image pushed: ${IMAGE}"
echo "   ✅ Supports: linux/amd64 (Intel/AMD servers)"
echo "   ✅ Supports: linux/arm64 (Mac M1/M2/M3)"
echo ""
echo "📋 Next steps on your server:"
echo "   1. Copy docker-compose.prod.yml and .env.production to server"
echo "   2. Run: docker compose -f docker-compose.prod.yml pull"
echo "   3. Run: docker compose -f docker-compose.prod.yml up -d"
