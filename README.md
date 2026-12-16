# AIxTech Crypto Trading System v201-Enhanced

> Enhanced paper-only automated cryptocurrency trading information system with advanced multi-factor adaptive strategies per asset class, refined indicators (Stochastic RSI proxy, Ultimate Oscillator proxy, Supertrend proxy, Hull MA proxy, TEMA proxy, enhanced multi-horizon confluence, adaptive asset-class weighting), advanced anomaly detection, and strengthened zero-trust cyber/data security architecture. Research and educational purposes only. Builds on v200 and prior + modular patterns from zeekiankok92.

**Disclaimer:** No live order execution, no withdrawal permissions, no financial advice. Cryptocurrency trading involves substantial risk of loss. This is a paper-only information and signal system.

## Overview
Further enhancements over v200:

- Added Stochastic RSI proxy for momentum extremes in ranging markets
- Added Ultimate Oscillator proxy for multi-timeframe momentum confirmation
- Added Supertrend proxy for adaptive trend following with volatility adjustment
- Added Hull Moving Average (HMA) proxy for reduced lag trend detection
- Added TEMA (Triple EMA) proxy for smoother trend signals
- Refined multi-horizon trend confluence with adaptive weighting per asset class and regime
- Improved anomaly detection incorporating new indicators (StochRSI, Ultimate, Supertrend divergence, Hull/TEMA crossovers)
- Strengthened zero-trust security: expanded secret redaction (more AI models, wallet formats including additional L2s, perps, modular chains, hardware wallets), refined AuditLog key rotation (every 3 events) with version tracking and chain integrity, enhanced input validation and sanitization, basic encryption stub for sensitive logs
- Synthetic data mode by default for CI and safe development
- Modular structure for extensibility, inspired by zeekiankok92 AI harness patterns

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m crypto_trading demo
PYTHONPATH=src python -m crypto_trading demo --asset-class defi
PYTHONPATH=src python -m crypto_trading demo --asset-class perp
PYTHONPATH=src python -m crypto_trading demo --asset-class layer2
PYTHONPATH=src python -m crypto_trading demo --asset-class meme
PYTHONPATH=src python -m crypto_trading demo --asset-class high_vol
```

## Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Strategies
See [docs/trading-strategies.md](docs/trading-strategies.md).

## Security
See [SECURITY.md](SECURITY.md).

## Licence
MIT
