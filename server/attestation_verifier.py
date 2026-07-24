"""
Server-Side Attestation Verifier
==================================
Verifies cryptographically signed KYC attestation payloads
from the Android app. Reference implementation.

Operations:
  1. Verify ECDSA-SHA256 signature on attestation payload
  2. Validate payload schema and decision
  3. Check timestamp freshness (anti-replay)
  4. Log decision for audit trail

Reference: Security Doc Section 5, Feature Ticket TICKET-023
"""

import os
import json
import time
import hashlib
import base64
import argparse
from datetime import datetime, timezone, timedelta
from typing import Optional, Tuple
from dataclasses import dataclass

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, utils
    from cryptography.exceptions import InvalidSignature
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    print("[WARN] `cryptography` not installed. Signature verification disabled.")


@dataclass
class VerificationResult:
    """Result of server-side attestation verification."""
    valid: bool = False
    decision: str = "UNKNOWN"
    confidence: float = 0.0
    device_id: str = ""
    timestamp: str = ""
    error: Optional[str] = None
    payload_hash: str = ""


class AttestationVerifier:
    """
    Server-side verifier for KYC attestation payloads.
    
    Expected payload format (from Android KycCryptoAttestation):
    {
        "version": "1.0",
        "device_id": "sha256-of-android-id",
        "timestamp_utc": "2026-01-01T00:00:00Z",
        "decision": "PASS|REVIEW|FAIL",
        "confidence": 0.95,
        "score_vector": {
            "quality": 0.92,
            "doc_confidence": 0.95,
            "ocr_confidence": 0.88,
            "tamper_score": 0.05,
            "liveness_score": 0.97,
            "match_score": 0.91
        },
        "doc_type": "AADHAAR_FRONT",
        "model_versions": {...},
        "signature": "base64-encoded-ECDSA-SHA256-signature"
    }
    """
    
    # Maximum age of a valid attestation (anti-replay) — Security Doc 3.4
    MAX_AGE_SECONDS = 120

    def __init__(self, public_key_path: Optional[str] = None):
        """
        Args:
            public_key_path: Path to the device's public key (PEM format).
                             In production, this comes from device registration.
        """
        self.public_key = None
        self._seen_nonces = {}  # nonce -> expiry epoch (in-memory replay store)
        if public_key_path and os.path.exists(public_key_path) and CRYPTO_AVAILABLE:
            with open(public_key_path, 'rb') as f:
                self.public_key = serialization.load_pem_public_key(f.read())

    def _check_nonce(self, nonce: str) -> bool:
        """Returns False when the nonce was already used (replay)."""
        now = time.time()
        self._seen_nonces = {n: exp for n, exp in self._seen_nonces.items() if exp > now}
        if nonce in self._seen_nonces:
            return False
        self._seen_nonces[nonce] = now + self.MAX_AGE_SECONDS + 60
        return True
    
    def verify(self, payload_json: str) -> VerificationResult:
        """
        Verify an attestation payload.
        
        Args:
            payload_json: JSON string of the attestation payload.
        
        Returns:
            VerificationResult indicating validity.
        """
        result = VerificationResult()
        
        try:
            payload = json.loads(payload_json)
        except json.JSONDecodeError as e:
            result.error = f"Invalid JSON: {e}"
            return result
        
        # === Step 1: Schema Validation ===
        required_fields = ['version', 'device_id', 'timestamp_utc', 'decision', 'confidence', 'score_vector', 'nonce']
        for field in required_fields:
            if field not in payload:
                result.error = f"Missing required field: {field}"
                return result
        
        result.device_id = payload['device_id']
        result.decision = payload['decision']
        result.confidence = payload['confidence']
        result.timestamp = payload['timestamp_utc']
        
        # === Step 2: Decision Validation ===
        if payload['decision'] not in ('PASS', 'REVIEW', 'FAIL'):
            result.error = f"Invalid decision: {payload['decision']}"
            return result
        
        # === Step 3: Timestamp Freshness (Anti-Replay) ===
        try:
            ts = datetime.fromisoformat(payload['timestamp_utc'].replace('Z', '+00:00'))
            now = datetime.now(timezone.utc)
            age = (now - ts).total_seconds()
            
            if age > self.MAX_AGE_SECONDS:
                result.error = f"Attestation too old: {age:.0f}s (max: {self.MAX_AGE_SECONDS}s)"
                return result
            
            if age < -30:  # Allow 30s clock skew
                result.error = f"Attestation timestamp is in the future"
                return result
        except ValueError as e:
            result.error = f"Invalid timestamp: {e}"
            return result
        
        # === Step 4: Score Consistency ===
        scores = payload.get('score_vector', {})
        for key, value in scores.items():
            if not isinstance(value, (int, float)):
                result.error = f"Invalid score value for {key}: {value}"
                return result
            if value < 0 or value > 1:
                result.error = f"Score {key} out of range [0, 1]: {value}"
                return result
        
        # === Step 5: Nonce Replay Check ===
        if not self._check_nonce(str(payload['nonce'])):
            result.error = "Nonce already used — replay rejected"
            return result

        # === Step 6: Signature Verification (fail closed) ===
        signature_b64 = payload.pop('signature', None)

        if not CRYPTO_AVAILABLE:
            result.error = "`cryptography` package not installed — cannot verify signature"
            return result
        if not signature_b64:
            result.error = "Missing signature"
            return result
        if not self.public_key:
            result.error = "No public key configured — refusing to accept unverified attestation"
            return result
        try:
            payload_bytes = json.dumps(payload, sort_keys=True).encode('utf-8')
            signature = base64.b64decode(signature_b64)

            self.public_key.verify(
                signature,
                payload_bytes,
                ec.ECDSA(hashes.SHA256())
            )
        except InvalidSignature:
            result.error = "Invalid signature — payload may have been tampered"
            return result
        except Exception as e:
            result.error = f"Signature verification failed: {e}"
            return result

        # === Step 7: Compute Payload Hash ===
        payload_str = json.dumps(payload, sort_keys=True)
        result.payload_hash = hashlib.sha256(payload_str.encode()).hexdigest()
        
        # All checks passed
        result.valid = True
        return result
    
    @staticmethod
    def generate_test_keypair(output_dir: str = '.'):
        """Generate test ECDSA key pair for development."""
        if not CRYPTO_AVAILABLE:
            print("[ERROR] `cryptography` package required for key generation.")
            return
        
        private_key = ec.generate_private_key(ec.SECP256R1())
        
        # Save private key
        priv_path = os.path.join(output_dir, 'test_private_key.pem')
        with open(priv_path, 'wb') as f:
            f.write(private_key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption()
            ))
        
        # Save public key
        pub_path = os.path.join(output_dir, 'test_public_key.pem')
        with open(pub_path, 'wb') as f:
            f.write(private_key.public_key().public_bytes(
                serialization.Encoding.PEM,
                serialization.SubjectPublicKeyInfo
            ))
        
        print(f"[KEYS] Private key: {priv_path}")
        print(f"[KEYS] Public key:  {pub_path}")
        return private_key
    
    @staticmethod
    def create_test_payload(private_key=None) -> str:
        """Create a test attestation payload for development."""
        payload = {
            "version": "1.0",
            "device_id": hashlib.sha256(b"test-device-001").hexdigest(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "nonce": base64.b64encode(os.urandom(16)).decode('utf-8'),
            "decision": "PASS",
            "confidence": 0.92,
            "score_vector": {
                "quality": 0.88,
                "doc_confidence": 0.95,
                "ocr_confidence": 0.91,
                "tamper_score": 0.08,
                "liveness_score": 0.93,
                "match_score": 0.87,
            },
            "doc_type": "AADHAAR_FRONT",
            "model_versions": {
                "action_2": "1.0.0",
                "action_3": "1.0.0",
                "action_5": "1.0.0",
                "action_7": "1.0.0",
                "action_8": "1.0.0",
                "action_9": "1.0.0",
            },
        }
        
        # Sign if private key available
        if private_key and CRYPTO_AVAILABLE:
            payload_bytes = json.dumps(payload, sort_keys=True).encode('utf-8')
            signature = private_key.sign(payload_bytes, ec.ECDSA(hashes.SHA256()))
            payload['signature'] = base64.b64encode(signature).decode('utf-8')
        
        return json.dumps(payload, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Server-side attestation verifier")
    parser.add_argument('--payload', type=str, help='Path to attestation JSON')
    parser.add_argument('--public-key', type=str, help='Path to public key PEM')
    parser.add_argument('--generate-keys', action='store_true')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    
    if args.generate_keys:
        AttestationVerifier.generate_test_keypair('server')
    
    elif args.test:
        print("=" * 50)
        print(" Server-Side Attestation Verification Test")
        print("=" * 50)
        
        # Generate test keys
        if CRYPTO_AVAILABLE:
            private_key = ec.generate_private_key(ec.SECP256R1())
            public_key = private_key.public_key()
        else:
            private_key = None
            public_key = None
        
        # Create signed test payload
        test_payload = AttestationVerifier.create_test_payload(private_key)
        print(f"\nTest Payload:\n{test_payload}\n")
        
        # Verify
        verifier = AttestationVerifier()
        if public_key and CRYPTO_AVAILABLE:
            # Set public key directly for test
            verifier.public_key = public_key
        
        result = verifier.verify(test_payload)
        print(f"Verification Result:")
        print(f"  Valid:      {result.valid}")
        print(f"  Decision:   {result.decision}")
        print(f"  Confidence: {result.confidence}")
        print(f"  Device ID:  {result.device_id[:16]}...")
        print(f"  Hash:       {result.payload_hash[:16]}...")
        if result.error:
            print(f"  Error:      {result.error}")
    
    elif args.payload:
        with open(args.payload) as f:
            payload_json = f.read()
        
        verifier = AttestationVerifier(public_key_path=args.public_key)
        result = verifier.verify(payload_json)
        
        print(json.dumps({
            'valid': result.valid,
            'decision': result.decision,
            'confidence': result.confidence,
            'error': result.error,
            'payload_hash': result.payload_hash,
        }, indent=2))
