# Deployment overlay: keep the gateway/runtime image unchanged underneath.
ARG HERMES_BASE_IMAGE=hermes:claude-owned-compaction-20261026
FROM ${HERMES_BASE_IMAGE}
USER root
COPY --chmod=755 docker/finance-dashboard/rootfs/ /
RUN chmod 0644 /opt/hermes/docker/finance-dashboard-launch.py \
      /etc/s6-overlay/s6-rc.d/finance-dashboard/type
# No local Chromium: browser_exec drives the desktop VM's headed Chrome over
# browser.cdp_url (the desktop-cdp-tunnel service). A headless Chromium here
# is what sites' bot checks kept blocking, so take it out rather than let a
# lost tunnel fall back to it: drop the pinned build, its pm fact and the
# baked path stage2-hook.sh checks.
RUN set -eu; \
    if [ -f /etc/hermes/chromium-executable-path ]; then \
        rm -rf "$(dirname "$(dirname "$(cat /etc/hermes/chromium-executable-path)")")" \
            /etc/hermes/chromium-executable-path; \
    fi; \
    python3 -c 'import json, pathlib; p = pathlib.Path("/opt/hermes/tools/facts.json"); d = json.loads(p.read_text()); d.get("packages", {}).pop("chromium", None); p.write_text(json.dumps(d, indent=2) + "\n")'; \
    ! ls -d /opt/hermes/tools/chromium-* 2>/dev/null
