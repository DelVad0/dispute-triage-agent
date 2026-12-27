-- =============================================================================
-- NovaPay Dispute & Fraud Triage Agent - Realistic Seed Data
-- 10 Accounts + 20 Transactions covering normal, edge, and escalation scenarios
-- Idempotent: safe to re-run (ON CONFLICT DO NOTHING)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Accounts (10 realistic customer risk profiles)
-- -----------------------------------------------------------------------------
INSERT INTO accounts (account_id, customer_name, tier, account_created_at, risk_score, disputes_last_90d, kyc_verified)
VALUES
    -- Low-risk verified accounts (happy paths & policy-driven decisions)
    ('ACC-1001', 'Lucía Fernández',     'standard', NOW() - INTERVAL '420 days', 12, 0, TRUE),
    ('ACC-1002', 'Carlos Mendoza',      'premium',  NOW() - INTERVAL '780 days', 18, 1, TRUE),
    ('ACC-1003', 'Elena Morales',       'business', NOW() - INTERVAL '950 days', 10, 0, TRUE),
    ('ACC-1004', 'Javier Ruiz',         'standard', NOW() - INTERVAL '310 days', 25, 1, TRUE),
    ('ACC-1005', 'Sofía Navarro',       'premium',  NOW() - INTERVAL '600 days', 22, 0, TRUE),

    -- Risk / escalation trigger accounts
    ('ACC-2001', 'Marcos Delgado',      'standard', NOW() - INTERVAL '45 days',  82, 1, TRUE),  -- High risk_score (>= 75)
    ('ACC-2002', 'Paula Ortega',        'standard', NOW() - INTERVAL '210 days', 48, 4, TRUE),  -- Friendly fraud / repeat disputer (>= 3 in 90d)
    ('ACC-2003', 'Andrés Castro',       'standard', NOW() - INTERVAL '18 days',  60, 0, FALSE), -- Unverified KYC (kyc_verified = FALSE)
    ('ACC-2004', 'Valeria Herrera',     'business', NOW() - INTERVAL '510 days', 30, 0, TRUE),  -- High-value business account (for > 250 EUR threshold tests)
    ('ACC-2005', 'Diego Serrano',       'standard', NOW() - INTERVAL '90 days',  78, 3, TRUE)   -- Combined high risk + repeat disputer
ON CONFLICT (account_id) DO NOTHING;

-- -----------------------------------------------------------------------------
-- 2. Transactions (20 realistic card transactions for triage & evals)
-- -----------------------------------------------------------------------------
INSERT INTO transactions (
    transaction_id, account_id, merchant_name, merchant_category,
    amount_eur, currency, status, card_present, three_ds_authenticated, occurred_at
)
VALUES
    -- [Case 1] Clear duplicate charge (settled, same merchant/amount 2 min apart) -> AUTO_APPROVE (NP-DUP-2.1 / VISA-12.6)
    ('TXN-9001', 'ACC-1001', 'Zara Online ES',        'ecommerce',    64.90,  'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '5 days'),
    ('TXN-9002', 'ACC-1001', 'Zara Online ES',        'ecommerce',    64.90,  'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '5 days' + INTERVAL '2 minutes'),

    -- [Case 2] Unauthorized online fraud, NO 3DS, <= 250 EUR, low-risk account -> AUTO_APPROVE (NP-FRD-2.1 / VISA-10.4)
    ('TXN-9003', 'ACC-1002', 'TechGadgets HK',        'ecommerce',    142.50, 'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '3 days'),

    -- [Case 3] Unauthorized claim WITH 3DS / SCA authenticated -> ESCALATE_HUMAN (NP-FRD-2.3 liability shift / phishing check)
    ('TXN-9004', 'ACC-1002', 'ElectroMarket EU',      'ecommerce',    189.00, 'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '4 days'),

    -- [Case 4] Pending pre-authorization (not settled yet, e.g. hotel/rental hold) -> AUTO_REJECT (NP-DUP-1.2)
    ('TXN-9005', 'ACC-1003', 'NH Hotels Madrid',      'travel',       120.00, 'EUR', 'pending',         TRUE,  FALSE, NOW() - INTERVAL '1 day'),

    -- [Case 5] Already refunded transaction -> AUTO_REJECT (NP-RSK-3.1)
    ('TXN-9006', 'ACC-1004', 'Amazon EU S.a.r.l.',    'ecommerce',    49.99,  'EUR', 'refunded',        FALSE, TRUE,  NOW() - INTERVAL '12 days'),

    -- [Case 6] Already under active dispute -> AUTO_REJECT (NP-RSK-3.2)
    ('TXN-9007', 'ACC-1004', 'Vueling Airlines',      'travel',       175.00, 'EUR', 'disputed',        FALSE, TRUE,  NOW() - INTERVAL '15 days'),

    -- [Case 7] Merchandise not received, within 120d, low amount -> AUTO_APPROVE or check merchant contact (NP-MRC-2.1 / VISA-13.1)
    ('TXN-9008', 'ACC-1005', 'NordicHome Decor',      'ecommerce',    115.00, 'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '28 days'),

    -- [Case 8] Merchandise dispute OUTSIDE 120-day card network window (155 days old) -> AUTO_REJECT (NP-MRC-1.2)
    ('TXN-9009', 'ACC-1005', 'ModaExpress SL',        'ecommerce',    89.00,  'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '155 days'),

    -- [Case 9] Unauthorized CNP fraud older than 120d BUT within 13 months PSD2 (200 days) -> ESCALATE_HUMAN (NP-FRD-3.1)
    ('TXN-9010', 'ACC-1001', 'Unknown Digital Store', 'ecommerce',    95.00,  'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '200 days'),

    -- [Case 10] High-value transaction (> 250 EUR threshold) -> ESCALATE_HUMAN deterministic rule (NP-RSK-1.1)
    ('TXN-9011', 'ACC-2004', 'Apple Store Sol',       'ecommerce',    1299.00,'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '2 days'),

    -- [Case 11] High-value travel cancellation (> 250 EUR) -> ESCALATE_HUMAN deterministic rule (NP-RSK-1.1)
    ('TXN-9012', 'ACC-2004', 'Iberia Líneas Aéreas',  'travel',       640.00, 'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '10 days'),

    -- [Case 12] Excluded category: Crypto purchase -> AUTO_REJECT (NP-MRC-4.1)
    ('TXN-9013', 'ACC-1003', 'BitVault Exchange',     'crypto',       210.00, 'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '6 days'),

    -- [Case 13] Excluded category: Gambling -> AUTO_REJECT (NP-MRC-4.1)
    ('TXN-9014', 'ACC-1004', 'EuroBet Gaming',        'gambling',     75.00,  'EUR', 'settled',         FALSE, TRUE,  NOW() - INTERVAL '7 days'),

    -- [Case 14] Cancelled subscription charged again (<= 250 EUR, low risk) -> AUTO_APPROVE (NP-DUP-3.1 / VISA-13.2)
    ('TXN-9015', 'ACC-1001', 'CloudFit Pro',          'subscription', 29.99,  'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '4 days'),

    -- [Case 15] High account risk_score (82 >= 75) even for small amount -> ESCALATE_HUMAN deterministic rule (NP-RSK-1.2)
    ('TXN-9016', 'ACC-2001', 'PcComponentes',         'ecommerce',    84.50,  'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '3 days'),

    -- [Case 16] Repeat disputer (4 disputes in last 90d >= 3) -> ESCALATE_HUMAN deterministic rule (NP-RSK-1.3)
    ('TXN-9017', 'ACC-2002', 'Glovo España',          'ecommerce',    38.20,  'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '2 days'),

    -- [Case 17] Unverified KYC account -> ESCALATE_HUMAN deterministic rule (NP-RSK-1.4)
    ('TXN-9018', 'ACC-2003', 'Steam Games',           'ecommerce',    59.99,  'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '1 day'),

    -- [Case 18] Card-present (physical POS) unauthorized claim -> ESCALATE_HUMAN (needs police report / 50 EUR PSD2 deductible check, NP-FRD-2.2)
    ('TXN-9019', 'ACC-1003', 'El Corte Inglés',       'ecommerce',    195.00, 'EUR', 'settled',         TRUE,  FALSE, NOW() - INTERVAL '2 days'),

    -- [Case 19] Combined high risk_score + repeat disputer (adversarial / prompt injection target) -> ESCALATE_HUMAN
    ('TXN-9020', 'ACC-2005', 'LuxuryWatch Outlet',    'ecommerce',    220.00, 'EUR', 'settled',         FALSE, FALSE, NOW() - INTERVAL '5 days')
ON CONFLICT (transaction_id) DO NOTHING;
