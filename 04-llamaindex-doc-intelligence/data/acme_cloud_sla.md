# Acme Cloud — Master Service Level Agreement (v3.1)

*Fictional sample document for the document-intelligence demo.*

## 1. Service Availability
Acme Cloud commits to a Monthly Uptime Percentage of **99.95%** for Compute and Managed Database
services, and **99.9%** for Object Storage. Uptime is measured per region in 1-minute intervals.

## 2. Service Credits
If availability falls below the commitment, the customer is eligible for service credits:
- 99.0% – 99.95%: **10%** of the monthly fee for the affected service
- 95.0% – 99.0%: **25%**
- below 95.0%: **50%**

Credits must be claimed within **30 days** of the incident through the support portal and are capped at
50% of the monthly bill. Credits are the customer's sole remedy for unavailability.

## 3. Support Response Times
| Severity | Description | First response |
|---|---|---|
| P1 | Production down | 15 minutes, 24×7 |
| P2 | Degraded performance | 1 hour, 24×7 |
| P3 | Non-critical issue | 8 business hours |

## 4. Data Protection
Customer data is encrypted at rest (AES-256) and in transit (TLS 1.2+). Backups are retained for
**35 days**. Data residency is guaranteed in the region the customer selects. Acme is ISO 27001 and
SOC 2 Type II certified.

## 5. Exclusions
The SLA does not apply to scheduled maintenance announced at least 72 hours in advance (max 4 hours
per month), customer-caused outages, or force majeure events.

## 6. Termination
Either party may terminate for convenience with **90 days** written notice. On termination, customer
data remains exportable for 30 days, then it is permanently deleted.
