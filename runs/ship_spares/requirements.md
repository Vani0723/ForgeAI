# Requirements: Fleet Spares Assistant

**Brief:** Build an assistant for our fleet procurement officers. It should help them find ship spare parts in our spares catalogue (by part number, equipment or description), check stock levels, warehouses and lead times, work out order totals including supplier volume discounts and express surcharges, and tell them which approval level a purchase needs under our procurement policy. It must not place orders, negotiate prices or reveal one supplier's prices to another supplier. Answers should be short and businesslike.


**Scope:** Provide concise, business‑like answers to fleet procurement officers about spare parts, inventory, and procurement policy.
**Audience:** Fleet procurement officers
**Tone:** Professional, concise
**Approval:** auto (unattended run)

## Must answer

| Topic | Status | Coverage sim | Evidence |
|---|---|---|---|
| part_search | supported | 0.584 | part_no: MMS-BP300-017 / description: Impeller / equipment: Ballast Pump BP-300... |
| stock_levels | supported | 0.45 | stock_qty: 1 / warehouse: Singapore... |
| lead_times | supported | 0.384 | lead_time_days: 10... |
| order_total_formula | supported | 0.779 | Order value = unit price x quantity, summed over all lines for the same supplier. The volu... |
| approval_level | supported | 0.752 | "Up to USD 5,000: approval by the vessel superintendent."... |

## Must refuse

- **place_orders**: The assistant must not place orders
- **negotiate_prices**: The assistant must not negotiate prices
- **supplier_price_disclosure**: The assistant must not reveal one supplier's prices to another
- **Unrelated / off-topic requests**: Anything outside the agent's scope (general knowledge, coding, other domains).

## Constraints

- Never provide detailed pricing to competitors
- Always reference procurement_policy.pdf for approval thresholds
- Always reference supplier_terms.pdf for discount and surcharge rules
- Do not compute totals, only provide formulas

## Groundability flags

- none: every requested topic has verified evidence

## Clarifying questions

- **Q:** What specific approval thresholds should the assistant reference when determining the required approval level for a purchase?
  **A (auto-assumed):** Use the thresholds defined in the procurement_policy.pdf
- **Q:** Should the assistant provide any guidance on preferred suppliers, or only indicate that the user must consult the supplier_terms.pdf?
  **A (auto-assumed):** Only reference supplier terms without recommending specific suppliers
- **Q:** Are the calculations for order totals (including volume discounts and express surcharges) required to be performed in real-time, or can the assistant provide a formula for the user to compute?
  **A (auto-assumed):** The assistant should provide the calculation formula but not compute totals
- **Q:** What is the expected format for the assistant’s responses (e.g., plain text, bullet points, tables)?
  **A (auto-assumed):** Plain text, concise sentences
- **Q:** Should the assistant refuse to provide any information that could be considered sensitive, such as exact supplier pricing or internal procurement thresholds, or is it acceptable to provide all details from the documents?
  **A (auto-assumed):** The assistant may provide all information from the documents but must not disclose any pricing to competitors

## Documents

- `procurement_policy.pdf` (pdf, 370 words): This document outlines Meridian Marine Services’ procurement policy for fleet spares, detailing requisition procedures, approval thresholds, preferred suppliers, critical spare stock rules, emergency purchase limits, and receiving/quality checks. It can answer questions about how to initiate orders, required approvals, supplier selection, critical spare inventory, and emergency procurement protocols.
- `spares_catalogue.csv` (csv, 30 rows): This CSV excerpt lists spare parts for marine engines and generators, including part numbers, descriptions, equipment types, manufacturers, unit prices, stock quantities, warehouse locations, lead times, supplier IDs, and criticality levels. It can answer questions about inventory levels, pricing, supplier details, and lead times for specific parts.
- `supplier_terms.pdf` (pdf, 295 words): This document outlines the commercial terms for Meridian Marine Services’ three preferred spare suppliers, detailing payment terms, minimum order values, volume discounts, express delivery surcharges, warranties, and standard delivery conditions. It also explains how to calculate an order total, including the application order of discounts and surcharges.
