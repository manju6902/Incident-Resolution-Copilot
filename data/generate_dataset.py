"""
data/generate_dataset.py
========================
Generates 5,000 realistic IT incident records with:
  - incident_text   : free-text description
  - resolution_note : how the incident was resolved
  - sop_reference   : which SOP was followed
  - root_cause      : root cause category
  - resolution_time : actual MTTR in minutes

Output : data/incidents.csv
         data/sops.csv
Run    : python data/generate_dataset.py
"""

import os, random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

np.random.seed(42)
random.seed(42)

N        = 5_000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Lookups ────────────────────────────────────────────────────────────────────
CATEGORIES   = ["Network","Application","Database","Security",
                 "Server","Storage","Email","Authentication"]
SERVICES     = ["ERP","CRM","HR Portal","Finance System","Email Gateway",
                 "VPN","Load Balancer","Database Cluster","API Gateway","Identity Provider"]
TEAMS        = ["NOC","Network Team","App Support","Database Team",
                 "Security Team","Windows Team","Linux Team"]
ENVIRONMENTS = ["Production","UAT","Staging","Development"]
PRIORITIES   = ["P1","P2","P3","P4"]
PRIORITY_W   = [0.08, 0.20, 0.45, 0.27]

FILL = dict(
    loc1   = ["HYD-DC1","MUM-DC2","DEL-HQ","BLR-OFF","CHN-DR"],
    loc2   = ["BLR-DR","PUN-OFF","KOL-HQ","AHM-DC3","HYD-DC2"],
    app    = ["ERP","CRM","HR Portal","Finance","API Gateway"],
    db     = ["MSSQL-PROD","MySQL-CLUSTER","Oracle-DB","PostgreSQL-01"],
    server = ["APP-SRV-01","DB-SRV-02","WEB-SRV-03","FILE-SRV-04"],
    domain = ["erp.company.com","crm.internal.net","mail.corp.com"],
    ip     = ["192.168.10.5","10.0.5.22","172.16.8.100"],
    n      = [12,25,48,100,200,350],
    pct    = [85,90,92,95,98],
    ms     = [250,500,800,1200,2000],
    mins   = [15,30,45,90],
    port   = [443,8080,3306,5432,1521],
)

# ── Incident text templates per category ──────────────────────────────────────
INCIDENT_TEMPLATES = {
    "Network": [
        "Network connectivity lost between {loc1} and {loc2}. Users unable to access shared resources. Packet loss at {pct}%.",
        "VPN tunnel dropped for {n} remote users. Unable to authenticate. Latency spiked to {ms}ms on core switch.",
        "BGP route flapping on WAN link between {loc1} and {loc2}. Intermittent outages affecting all traffic.",
        "Firewall rule blocking inbound traffic on port {port}. Application {app} unreachable from external network.",
        "Core switch at {loc1} showing high CPU at {pct}%. Network degradation affecting {n} users.",
    ],
    "Application": [
        "{app} throwing HTTP 500 errors for all users since {mins} minutes. Logs show null pointer exception.",
        "Login page for {app} not loading. HTTP 503 service unavailable. Load balancer health check failing.",
        "Memory leak in {app} causing gradual slowdown. Response time degraded to {ms}ms. Restart needed.",
        "{app} deployment failed after release. Rollback initiated but service still degraded for {n} users.",
        "API endpoint /api/v2/orders in {app} returning 404. Recent config change suspected root cause.",
    ],
    "Database": [
        "{db} running at {pct}% CPU. All queries timing out after 30 seconds. {n} transactions queued.",
        "Replication lag on {db} replica reached {mins} minutes. Read queries returning stale data.",
        "Deadlock detected in {db}. {n} transactions rolled back automatically. Application errors spiking.",
        "{db} disk at {pct}% capacity. Write operations failing. Immediate cleanup or expansion needed.",
        "Connection pool exhausted on {db}. Max {n} connections reached. New requests being refused.",
    ],
    "Security": [
        "Multiple failed login attempts from IP {ip} on {app} admin portal. Possible brute force attack.",
        "Unauthorized access attempt detected on server {server}. Account locked. Security audit initiated.",
        "SSL certificate for {domain} expired. HTTPS connections failing for all users.",
        "Suspicious outbound traffic to external IP {ip} detected. Possible data exfiltration attempt.",
        "Privilege escalation attempt logged on {server}. User account suspended pending investigation.",
    ],
    "Server": [
        "Server {server} CPU at {pct}% for {mins} minutes. Application response severely degraded.",
        "{server} memory at {pct}%. OOM killer terminated critical process. Service restarted automatically.",
        "{server} rebooted unexpectedly. No planned maintenance. Core dump available for analysis.",
        "Disk I/O bottleneck on {server}. Write latency {ms}ms. RAID array showing degraded status.",
        "NTP sync failure on {server}. Time drift of {mins} minutes causing authentication failures.",
    ],
    "Storage": [
        "SAN volume for {app} at {pct}% capacity. Write failures starting. Immediate expansion required.",
        "NFS mount point unresponsive on {n} hosts. Storage array showing controller errors.",
        "Backup job for {app} failed {n} consecutive times. RPO at risk. Investigation needed.",
        "iSCSI connection drops causing data corruption risk on {server}. Multipath failover activated.",
        "Snapshot deletion job stuck for {mins} minutes. Storage volume locked. Manual intervention needed.",
    ],
    "Email": [
        "Email delivery delayed by {mins} minutes. Exchange queue backlog at {n} messages.",
        "Outbound emails from {domain} being rejected. Domain blacklisted by external spam filter.",
        "Outlook connectivity failing for {n} users in {loc1}. Autodiscover service not responding.",
        "Email gateway {server} disk at {pct}%. Mail spool full. Incoming messages being rejected.",
        "Distribution group {app} not receiving external emails. Mail flow rule misconfiguration suspected.",
    ],
    "Authentication": [
        "Active Directory replication failure between {loc1} and {loc2}. Login failures for {n} users.",
        "LDAP service on {server} unresponsive. All application authentications failing.",
        "SSO service down. Users unable to access {app} and {n} other integrated applications.",
        "MFA service timeout. Users bypassing second factor due to service unavailability.",
        "Password reset portal returning errors. {n} users locked out unable to self-service.",
    ],
}

# ── Resolution note templates ──────────────────────────────────────────────────
RESOLUTION_TEMPLATES = {
    "Network": [
        "Identified failed uplink port on core switch at {loc1}. Replaced SFP module and restored connectivity. Verified BGP routes stable.",
        "VPN concentrator restarted. Certificate renewed. Tunnel re-established for all {n} users. Root cause: certificate expiry.",
        "Firewall rule updated to allow traffic on port {port}. Change ticket raised. Service restored in {mins} minutes.",
        "BGP dampening configured on flapping route. Underlying fibre issue reported to ISP. Failover to secondary link.",
        "Network loop detected and resolved by disabling STP port. Switch config backed up. Monitoring alerts configured.",
    ],
    "Application": [
        "Null pointer exception traced to missing config value after deployment. Config updated. {app} restarted successfully.",
        "Load balancer health check fixed. Unhealthy instance removed from pool. {app} restored. Post-mortem scheduled.",
        "Memory leak resolved by applying vendor patch. JVM heap size increased. Monitoring threshold set.",
        "Rollback to previous version {app} v2.1.3 completed. Service restored. Root cause in new code identified.",
        "Config change reverted. API endpoint restored. Change management process review initiated.",
    ],
    "Database": [
        "Killed long-running queries blocking CPU. Index rebuild scheduled. Connection pool tuned. {db} stable.",
        "Replica lag resolved by restarting replication thread. Network latency between primary and replica investigated.",
        "Deadlock resolved by optimising transaction order in application code. Database statistics updated.",
        "Emergency disk cleanup performed — logs purged, old partitions dropped. Added {pct}GB capacity via LUN expansion.",
        "Connection pool limit increased from {n} to 200. Application connection leak fixed. Monitoring added.",
    ],
    "Security": [
        "IP {ip} blocked at firewall. Account locked. Incident escalated to Security team. Forensic review initiated.",
        "Unauthorised account disabled. Access logs reviewed. No data exfiltration confirmed. Security patch applied.",
        "SSL certificate renewed via Let's Encrypt automation. Auto-renewal configured to avoid recurrence.",
        "Outbound traffic blocked. Affected system isolated for forensic analysis. Malware scan initiated.",
        "Privilege escalation vector patched. User account re-provisioned with least privilege. Audit log reviewed.",
    ],
    "Server": [
        "CPU spike caused by runaway cron job. Job killed and rescheduled. Process monitoring alert added.",
        "OOM caused by memory leak in background service. Service patched and restarted. Memory limit set.",
        "Server rebooted due to kernel panic. Crash dump analysed. Faulty kernel module disabled.",
        "RAID array rebuilt after disk replacement. I/O performance restored. Spare disk inventory checked.",
        "NTP server reconfigured. Time sync restored. Authentication services normalised.",
    ],
    "Storage": [
        "LUN expanded by 500GB. Old snapshots purged. Monitoring threshold adjusted to alert at {pct}%.",
        "iSCSI multipath reconfigured. Storage controller firmware updated. All hosts remounted successfully.",
        "Backup job fixed — destination path permissions corrected. Test restore verified successfully.",
        "NFS mount restored after storage controller failover. Client mounts re-established on all {n} hosts.",
        "Snapshot deletion job killed and restarted. Volume unlocked. Automation script corrected.",
    ],
    "Email": [
        "Email queue cleared after increasing disk space. MX records verified. Delivery normalised.",
        "Domain delisted from spam blacklist. SPF and DKIM records updated. External delivery restored.",
        "Autodiscover SRV record corrected in DNS. Outlook profiles rebuilt for affected {n} users.",
        "Mail spool cleared. Gateway disk expanded. Inbound mail flow restored. Alerting threshold lowered.",
        "Mail flow rule corrected. Distribution group external sender restriction removed. Tested successfully.",
    ],
    "Authentication": [
        "AD replication force-synced. Replication topology verified. SYSVOL sync restored between DCs.",
        "LDAP service restarted on {server}. Connection pool tuned. All application logins restored.",
        "SSO service pods restarted in Kubernetes. Health checks passing. All {n} integrated apps verified.",
        "MFA service scaled up. Backup MFA method enabled for users. Root cause: resource exhaustion.",
        "Password reset portal config corrected. IIS application pool recycled. Self-service restored.",
    ],
}

# ── SOP templates ──────────────────────────────────────────────────────────────
SOPS = {
    "Network":        "SOP-NET-001: Network Outage Response — Check uplinks → Isolate segment → Verify BGP/OSPF → Escalate to Network Team → Update CMDB",
    "Application":    "SOP-APP-002: Application Failure Response — Check logs → Restart service → Rollback if needed → Notify App Support → RCA within 24h",
    "Database":       "SOP-DB-003: Database Incident Response — Check connections → Kill blocking queries → Check disk/memory → Escalate to DBA team → Schedule maintenance",
    "Security":       "SOP-SEC-004: Security Incident Response — Isolate system → Block source IP → Notify Security team → Preserve logs → Initiate forensic review",
    "Server":         "SOP-SRV-005: Server Down Response — Check ping/SSH → Review system logs → Check resources → Restart services → Escalate if hardware fault",
    "Storage":        "SOP-STG-006: Storage Incident Response — Check volume capacity → Review I/O errors → Expand LUN if needed → Verify backups → Update monitoring",
    "Email":          "SOP-EML-007: Email Service Response — Check mail queue → Verify MX records → Check spam blacklists → Restart mail services → Test delivery",
    "Authentication": "SOP-AUTH-008: Authentication Failure Response — Check AD replication → Verify LDAP/SSO → Reset affected accounts → Test logins → Update runbook",
}

ROOT_CAUSES = {
    "Network":        ["Port failure","Certificate expiry","BGP flapping","Firewall misconfiguration","Network loop"],
    "Application":    ["Code bug","Config error","Memory leak","Failed deployment","Missing dependency"],
    "Database":       ["Query bottleneck","Replication lag","Deadlock","Disk full","Connection exhaustion"],
    "Security":       ["Brute force attack","Unauthorized access","Expired certificate","Malware","Privilege escalation"],
    "Server":         ["Resource exhaustion","Memory leak","Kernel panic","Hardware failure","NTP drift"],
    "Storage":        ["Capacity exceeded","Controller failure","Backup failure","iSCSI drop","Snapshot lock"],
    "Email":          ["Queue backlog","Blacklisting","DNS misconfiguration","Disk full","Mail rule error"],
    "Authentication": ["AD replication failure","LDAP crash","SSO outage","MFA unavailability","Portal error"],
}

MTTR_MINS = {
    "P1": (15,  120),
    "P2": (30,  240),
    "P3": (60,  480),
    "P4": (120, 1440),
}


def fill(tmpl):
    for k, vals in FILL.items():
        if "{"+k+"}" in tmpl:
            tmpl = tmpl.replace("{"+k+"}", str(random.choice(vals)))
    return tmpl


def make_ticket(idx):
    cat      = random.choice(CATEGORIES)
    priority = np.random.choice(PRIORITIES, p=PRIORITY_W)
    p_num    = int(priority[1])

    incident_text   = fill(random.choice(INCIDENT_TEMPLATES[cat]))
    resolution_note = fill(random.choice(RESOLUTION_TEMPLATES[cat]))
    sop_ref         = SOPS[cat]
    root_cause      = random.choice(ROOT_CAUSES[cat])
    lo, hi          = MTTR_MINS[priority]
    resolution_time = random.randint(lo, hi)

    affected        = max(1, int(np.random.exponential({1:500,2:150,3:30,4:5}[p_num])))
    svc_crit        = int(np.clip(np.random.normal({1:9,2:7.5,3:5.5,4:3}[p_num], 1.2), 1, 10))
    sla_breach      = int(np.random.rand() < {1:.70,2:.55,3:.20,4:.05}[p_num])
    escalated       = int(np.random.rand() < {1:.60,2:.35,3:.10,4:.03}[p_num])
    env             = np.random.choice(ENVIRONMENTS,
                        p={1:[.90,.06,.03,.01],2:[.70,.18,.08,.04],
                           3:[.40,.25,.22,.13],4:[.15,.20,.30,.35]}[p_num])

    days_ago = random.randint(0, 365)
    ts       = datetime.now() - timedelta(days=days_ago,
                                           hours=random.randint(0,23),
                                           minutes=random.randint(0,59))
    resolved_at = ts + timedelta(minutes=resolution_time)

    return {
        "ticket_id":           f"INC{idx:06d}",
        "created_at":          ts.strftime("%Y-%m-%d %H:%M:%S"),
        "resolved_at":         resolved_at.strftime("%Y-%m-%d %H:%M:%S"),
        "category":            cat,
        "priority":            priority,
        "service":             random.choice(SERVICES),
        "environment":         env,
        "assigned_team":       random.choice(TEAMS),
        "affected_users":      affected,
        "service_criticality": svc_crit,
        "sla_breach":          sla_breach,
        "escalated":           escalated,
        "root_cause":          root_cause,
        "resolution_time_min": resolution_time,
        "incident_text":       incident_text,
        "resolution_note":     resolution_note,
        "sop_reference":       sop_ref,
    }


if __name__ == "__main__":
    print("Generating 5,000 incident tickets with resolution notes...")
    records = [make_ticket(i+1) for i in range(N)]
    df      = pd.DataFrame(records)

    incidents_path = os.path.join(BASE_DIR, "incidents.csv")
    df.to_csv(incidents_path, index=False)
    print(f"✅  incidents.csv  →  {len(df)} records")

    # Also save SOPs as separate file
    sops_df = pd.DataFrame([
        {"sop_id": f"SOP-{i+1:03d}", "category": cat, "sop_text": text}
        for i, (cat, text) in enumerate(SOPS.items())
    ])
    sops_path = os.path.join(BASE_DIR, "sops.csv")
    sops_df.to_csv(sops_path, index=False)
    print(f"✅  sops.csv       →  {len(sops_df)} SOPs")

    print(f"\nPriority distribution:")
    for p, c in df["priority"].value_counts().sort_index().items():
        print(f"  {p}: {c:4d}  ({c/N*100:.1f}%)  {'█'*int(c/40)}")

    print(f"\nCategory distribution:")
    for cat, c in df["category"].value_counts().items():
        print(f"  {cat:<18}: {c}")

    print(f"\nAvg resolution time by priority:")
    for p in PRIORITIES:
        avg = df[df["priority"]==p]["resolution_time_min"].mean()
        print(f"  {p}: {avg:.0f} min")
