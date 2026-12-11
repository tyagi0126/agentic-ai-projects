# Nimbus Labs — Information Security Standards

*Fictional sample document for the RAG demo.*

## SEC-01 Passwords and MFA
Passwords must be at least 14 characters. Multi-factor authentication (MFA) is mandatory for email,
the VPN, source control and the cloud console. Hardware security keys (FIDO2) are required for
production administrators. Passwords must never be reused across systems.

## SEC-04 Data Classification
Data is classified as Public, Internal, Confidential or Restricted. Customer personal data (PII) is
Restricted and may only be stored in the approved data platform in the ap-south-1 region.
Restricted data must never be pasted into public AI tools or chatbots.

## SEC-07 Remote Access
Remote work requires the corporate VPN (WireGuard) and a company-managed laptop with full-disk
encryption enabled. Personal devices may access email via the mobile app only. Public Wi-Fi is
permitted only while connected to the VPN.

## SEC-09 Incident Reporting
Suspected security incidents — phishing, lost devices, leaked credentials — must be reported to
security@nimbuslabs.example within 1 hour of discovery, or via the #sec-incident Slack channel.
Lost laptops are remotely wiped within 4 hours of the report.

## SEC-12 Access Reviews
Managers review their team's system access every quarter. Access for leavers is revoked within
24 hours of their last working day.
