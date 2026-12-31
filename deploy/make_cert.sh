#!/bin/sh
# Crée un certificat auto-signé : les navigateurs mobiles n'autorisent l'accès
# aux capteurs de mouvement que sur une page HTTPS.
cd "$(dirname "$0")"
mkdir -p cert
IP=$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}')
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout cert/key.pem -out cert/cert.pem \
  -subj "/CN=HAR demo" \
  -addext "subjectAltName=IP:${IP:-127.0.0.1},IP:127.0.0.1,DNS:localhost" 2>/dev/null \
|| openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout cert/key.pem -out cert/cert.pem -subj "/CN=HAR demo"
echo "Certificat créé dans cert/ (adresse IP : ${IP:-inconnue})"
