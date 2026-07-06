// pm2 process def for the pocker_d8 miner (old-layout, model/poker44_miner.py).
// Wallet + port come from .env (gitignored, single source of truth).
//   pm2 start ecosystem.config.js && pm2 save
const fs = require("fs");
const { execSync } = require("child_process");

const REPO = __dirname;
const MODEL = `${REPO}/model`;
// d8 ships no venv of its own; reuse the sibling d0 env (bittensor + sklearn).
const PY = process.env.POKER44_PY || "/root/my_pocker/pocker_d0/miner_env/bin/python";

function loadEnv(p) {
  const out = {};
  try {
    for (const raw of fs.readFileSync(p, "utf8").split("\n")) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const i = line.indexOf("=");
      if (i > 0) out[line.slice(0, i).trim()] = line.slice(i + 1).trim().replace(/^["']|["']$/g, "");
    }
  } catch (e) {}
  return out;
}
const E = { ...loadEnv(`${REPO}/.env`), ...process.env };

const WALLET = E.POKER44_WALLET_NAME;
const HOTKEY = E.POKER44_WALLET_HOTKEY;
const NETUID = E.POKER44_NETUID || "126";
const PORT = E.POKER44_AXON_PORT || "8091";
const REPO_URL = E.POKER44_MODEL_REPO_URL || "";
if (!WALLET || !HOTKEY) {
  throw new Error("pocker_d8: missing POKER44_WALLET_NAME / POKER44_WALLET_HOTKEY in .env");
}

let REPO_COMMIT = "";
try { REPO_COMMIT = execSync(`git -C ${REPO} rev-parse HEAD`).toString().trim(); } catch (e) {}

module.exports = {
  apps: [
    {
      name: "poker44_miner_d8",
      script: `${MODEL}/poker44_miner.py`,
      interpreter: PY,
      cwd: REPO,
      args: [
        "--netuid", NETUID,
        "--wallet.name", WALLET,
        "--wallet.hotkey", HOTKEY,
        "--subtensor.network", "finney",
        "--axon.port", PORT,
        "--logging.debug",
        "--blacklist.force_validator_permit",
      ].join(" "),
      env: {
        ...E,
        POKER44_REPO: REPO,
        PYTHONPATH: REPO,
        POKER44_MODEL_REPO_URL: REPO_URL,
        POKER44_MODEL_REPO_COMMIT: REPO_COMMIT,
      },
      autorestart: true, max_restarts: 20, min_uptime: "30s",
      restart_delay: 5000, kill_timeout: 10000,
    },
  ],
};
