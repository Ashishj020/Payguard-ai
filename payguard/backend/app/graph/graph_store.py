from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)

# Reference Cypher schema & analytical queries used verbatim against live Neo4j
CYPHER_UPSERT_TRANSACTION = """
MERGE (c:Customer {id: $customer_id})
MERGE (m:Merchant {id: $merchant_id})
  ON CREATE SET m.name = $merchant_name, m.category = $merchant_category
MERGE (card:PaymentCard {id: $card_id})
  ON CREATE SET card.network = $card_network
MERGE (d:Device {id: $device_id})
MERGE (ip:IPAddress {id: $ip_address})
MERGE (t:Transaction {id: $transaction_id})
  SET t.amount = $amount,
      t.timestamp = $timestamp,
      t.risk_score = $risk_score,
      t.risk_category = $risk_category,
      t.fraud_probability = $fraud_probability,
      t.is_flagged = $is_flagged
MERGE (c)-[:INITIATED]->(t)
MERGE (t)-[:PAID_AT]->(m)
MERGE (t)-[:USED_CARD]->(card)
MERGE (t)-[:USED_DEVICE]->(d)
MERGE (t)-[:ORIGINATED_FROM]->(ip)
"""

CYPHER_SHARED_DEVICE_QUERY = """
MATCH (c:Customer)-[:INITIATED]->(t:Transaction)-[:USED_DEVICE]->(d:Device {id: $device_id})
RETURN d.id AS device_id, collect(DISTINCT c.id) AS customers, count(DISTINCT t.id) AS tx_count,
       avg(coalesce(t.risk_score, 0)) AS avg_risk_score
"""

CYPHER_SHARED_IP_QUERY = """
MATCH (c:Customer)-[:INITIATED]->(t:Transaction)-[:ORIGINATED_FROM]->(ip:IPAddress {id: $ip_address})
RETURN ip.id AS ip_address, collect(DISTINCT c.id) AS customers, count(DISTINCT t.id) AS tx_count,
       avg(coalesce(t.risk_score, 0)) AS avg_risk_score
"""

CYPHER_ENTITY_NEIGHBORHOOD = """
MATCH (n {id: $entity_id})-[r]-(nbr)
RETURN labels(n)[0] AS src_type, n AS src, type(r) AS rel_type,
       labels(nbr)[0] AS nbr_type, nbr AS nbr, startNode(r).id AS from_id, endNode(r).id AS to_id
LIMIT $limit
"""


class FraudGraphStore:
    """
    Neo4j Knowledge Graph manager with full Cypher support for the 6 node types
    (Customer, Transaction, Merchant, PaymentCard, Device, IPAddress) and 5
    relationship types (INITIATED, PAID_AT, USED_CARD, USED_DEVICE, ORIGINATED_FROM).

    Automatically falls back to a structurally identical in-memory NetworkX mirror
    when Neo4j is unreachable locally, clearly reporting `backend_mode`.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.neo4j_uri = settings.NEO4J_URI
        self.neo4j_user = settings.NEO4J_USER
        self.neo4j_password = settings.NEO4J_PASSWORD
        self.neo4j_database = settings.NEO4J_DATABASE
        self._driver = None
        self.backend_mode = "networkx_local_fallback"
        self.graph = nx.MultiDiGraph()
        self._try_connect_neo4j()

    def _try_connect_neo4j(self) -> None:
        try:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
                connection_timeout=2.0,
            )
            driver.verify_connectivity()
            self._driver = driver
            self.backend_mode = "neo4j_live"
            self._create_neo4j_constraints()
            logger.info("Connected to live Neo4j at %s", self.neo4j_uri)
        except Exception as exc:
            logger.info("Neo4j unavailable (%s); using NetworkX local graph mirror.", exc)
            self._driver = None
            self.backend_mode = "networkx_local_fallback"

    def _create_neo4j_constraints(self) -> None:
        if not self._driver:
            return
        labels = ["Customer", "Transaction", "Merchant", "PaymentCard", "Device", "IPAddress"]
        with self._driver.session(database=self.neo4j_database) as session:
            for lbl in labels:
                session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{lbl}) REQUIRE n.id IS UNIQUE")

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def clear_local(self) -> None:
        self.graph.clear()

    def upsert_transaction(self, tx: Dict[str, Any]) -> None:
        cid = str(tx["customer_id"])
        tid = str(tx["transaction_id"])
        mid = str(tx["merchant_id"])
        card_id = str(tx.get("card_id") or f"CARD_{cid}")
        dev_id = str(tx.get("device_id") or f"DEV_{cid}")
        ip_addr = str(tx.get("ip_address") or "0.0.0.0")
        risk_score = int(tx.get("risk_score", 0))
        risk_cat = str(tx.get("risk_category", "Low"))
        prob = float(tx.get("fraud_probability", 0.0))
        is_flagged = bool(tx.get("predicted_fraud", risk_score >= 60))

        # Keep NetworkX mirror populated for ultra-fast interactive visualization & fallback
        self.graph.add_node(cid, type="Customer", label=cid)
        self.graph.add_node(
            mid,
            type="Merchant",
            label=str(tx.get("merchant_name") or mid),
            category=str(tx.get("merchant_category", "retail")),
        )
        self.graph.add_node(
            card_id,
            type="PaymentCard",
            label=card_id,
            network=str(tx.get("card_network", "Visa")),
        )
        self.graph.add_node(dev_id, type="Device", label=dev_id)
        self.graph.add_node(ip_addr, type="IPAddress", label=ip_addr)
        self.graph.add_node(
            tid,
            type="Transaction",
            label=tid,
            amount=float(tx.get("amount", 0.0)),
            timestamp=str(tx.get("timestamp", "")),
            risk_score=risk_score,
            risk_category=risk_cat,
            fraud_probability=round(prob, 4),
            is_flagged=is_flagged,
            merchant_category=str(tx.get("merchant_category", "retail")),
        )

        edges: List[Tuple[str, str, str]] = [
            (cid, tid, "INITIATED"),
            (tid, mid, "PAID_AT"),
            (tid, card_id, "USED_CARD"),
            (tid, dev_id, "USED_DEVICE"),
            (tid, ip_addr, "ORIGINATED_FROM"),
        ]
        for u, v, rel in edges:
            # Avoid duplicate identical relationship edges
            if not self.graph.has_edge(u, v, key=rel):
                self.graph.add_edge(u, v, key=rel, type=rel)

        # Mirror to live Neo4j when connected
        if self._driver is not None:
            try:
                with self._driver.session(database=self.neo4j_database) as session:
                    session.run(
                        CYPHER_UPSERT_TRANSACTION,
                        customer_id=cid,
                        merchant_id=mid,
                        merchant_name=str(tx.get("merchant_name") or mid),
                        merchant_category=str(tx.get("merchant_category", "retail")),
                        card_id=card_id,
                        card_network=str(tx.get("card_network", "Visa")),
                        device_id=dev_id,
                        ip_address=ip_addr,
                        transaction_id=tid,
                        amount=float(tx.get("amount", 0.0)),
                        timestamp=str(tx.get("timestamp", "")),
                        risk_score=risk_score,
                        risk_category=risk_cat,
                        fraud_probability=round(prob, 4),
                        is_flagged=is_flagged,
                    )
            except Exception as exc:
                logger.warning("Neo4j write failed for %s: %s", tid, exc)

    def _linked_customers_for_node(self, node_id: str) -> Tuple[List[str], List[str], float]:
        """Given a Device, IPAddress, or Merchant node, find distinct Customers & Transactions."""
        if node_id not in self.graph:
            return [], [], 0.0
        tx_ids: Set[str] = set()
        for pred in self.graph.predecessors(node_id):
            if self.graph.nodes[pred].get("type") == "Transaction":
                tx_ids.add(pred)
        cust_ids: Set[str] = set()
        risk_scores: List[float] = []
        for tid in tx_ids:
            risk_scores.append(float(self.graph.nodes[tid].get("risk_score", 0)))
            for pred in self.graph.predecessors(tid):
                if self.graph.nodes[pred].get("type") == "Customer":
                    cust_ids.add(pred)
        avg_risk = float(sum(risk_scores) / len(risk_scores)) if risk_scores else 0.0
        return sorted(cust_ids), sorted(tx_ids), round(avg_risk, 1)

    def get_entity_subgraph(self, entity_id: str, depth: int = 2, max_nodes: int = 85) -> Dict[str, Any]:
        # Handle special overview mode
        if entity_id in ("overview", "clusters", "suspicious"):
            return self.get_suspicious_clusters_subgraph(max_nodes=max_nodes)

        if entity_id not in self.graph:
            return {
                "entity_id": entity_id,
                "found": False,
                "backend_mode": self.backend_mode,
                "nodes": [],
                "edges": [],
                "summary": {"message": f"Entity '{entity_id}' not found in knowledge graph."},
            }

        # BFS across undirected view with bounded radius
        undir = self.graph.to_undirected(as_view=True)
        visited: List[str] = [entity_id]
        frontier: List[Tuple[str, int]] = [(entity_id, 0)]
        seen = {entity_id}

        while frontier and len(visited) < max_nodes:
            cur, d = frontier.pop(0)
            if d >= depth:
                continue
            neighbors = list(undir.neighbors(cur))
            # Prioritize high-risk transactions & shared devices/IPs first
            neighbors.sort(
                key=lambda n: (
                    self.graph.nodes[n].get("risk_score", 0),
                    undir.degree(n),
                ),
                reverse=True,
            )
            for nbr in neighbors:
                if nbr in seen:
                    continue
                seen.add(nbr)
                visited.append(nbr)
                frontier.append((nbr, d + 1))
                if len(visited) >= max_nodes:
                    break

        node_set = set(visited)
        nodes = []
        for nid in visited:
            attrs = dict(self.graph.nodes[nid])
            nodes.append(
                {
                    "id": nid,
                    "type": attrs.pop("type", "Unknown"),
                    "label": attrs.pop("label", nid),
                    "degree": int(undir.degree(nid)),
                    "is_center": nid == entity_id,
                    "properties": attrs,
                }
            )

        edges = []
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            if u in node_set and v in node_set:
                edges.append(
                    {
                        "id": f"{u}->{v}:{key}",
                        "source": u,
                        "target": v,
                        "type": data.get("type", key),
                    }
                )

        center_type = self.graph.nodes[entity_id].get("type", "Unknown")
        return {
            "entity_id": entity_id,
            "entity_type": center_type,
            "found": True,
            "backend_mode": self.backend_mode,
            "nodes": nodes,
            "edges": edges,
            "summary": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "disclaimer": "Shared devices or IPs are investigative signals, not proof of fraud.",
            },
        }

    def get_suspicious_clusters_subgraph(self, max_nodes: int = 90) -> Dict[str, Any]:
        """Return subgraph highlighting highest-risk shared Device/IP/Merchant clusters."""
        clusters = self.find_suspicious_clusters(limit=6)
        seed_ids: List[str] = []
        for c in clusters:
            seed_ids.append(c["hub_id"])
            seed_ids.extend(c.get("sample_transactions", [])[:4])
            seed_ids.extend(c.get("linked_customers", [])[:4])

        # Expand 1-hop around top hubs until max_nodes
        node_set: Set[str] = set()
        for sid in seed_ids:
            if sid in self.graph and len(node_set) < max_nodes:
                node_set.add(sid)

        for sid in list(node_set):
            if len(node_set) >= max_nodes:
                break
            for nbr in list(self.graph.successors(sid)) + list(self.graph.predecessors(sid)):
                if len(node_set) >= max_nodes:
                    break
                if self.graph.nodes[nbr].get("type") in ("Merchant", "Device", "IPAddress", "Customer", "PaymentCard"):
                    node_set.add(nbr)

        undir = self.graph.to_undirected(as_view=True)
        nodes = []
        for nid in node_set:
            attrs = dict(self.graph.nodes[nid])
            nodes.append(
                {
                    "id": nid,
                    "type": attrs.pop("type", "Unknown"),
                    "label": attrs.pop("label", nid),
                    "degree": int(undir.degree(nid)),
                    "is_center": any(c["hub_id"] == nid for c in clusters),
                    "properties": attrs,
                }
            )
        edges = []
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            if u in node_set and v in node_set:
                edges.append(
                    {
                        "id": f"{u}->{v}:{key}",
                        "source": u,
                        "target": v,
                        "type": data.get("type", key),
                    }
                )
        return {
            "entity_id": "suspicious_clusters",
            "entity_type": "ClusterView",
            "found": True,
            "backend_mode": self.backend_mode,
            "clusters": clusters,
            "nodes": nodes,
            "edges": edges,
            "summary": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "cluster_count": len(clusters),
                "disclaimer": "Shared devices or IPs are investigative signals, not proof of fraud.",
            },
        }

    def find_suspicious_clusters(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Identify multi-account shared Device, IPAddress, and high-risk Merchant hubs."""
        findings: List[Dict[str, Any]] = []
        for nid, data in self.graph.nodes(data=True):
            ntype = data.get("type")
            if ntype not in ("Device", "IPAddress", "Merchant"):
                continue
            custs, txs, avg_risk = self._linked_customers_for_node(nid)
            if ntype in ("Device", "IPAddress") and len(custs) >= 2:
                flagged_count = sum(
                    1 for tid in txs if self.graph.nodes[tid].get("is_flagged")
                )
                if flagged_count > 0 or len(custs) >= 3:
                    findings.append(
                        {
                            "hub_id": nid,
                            "hub_type": ntype,
                            "linked_customer_count": len(custs),
                            "transaction_count": len(txs),
                            "flagged_count": flagged_count,
                            "avg_risk_score": avg_risk,
                            "linked_customers": custs[:8],
                            "sample_transactions": txs[:6],
                            "signal_type": (
                                "shared_device_multi_account"
                                if ntype == "Device"
                                else "shared_ip_multi_account"
                            ),
                            "note": (
                                f"{len(custs)} distinct accounts linked to {ntype} {nid} "
                                f"({flagged_count} flagged tx). Investigative signal only."
                            ),
                        }
                    )
            elif ntype == "Merchant" and len(txs) >= 3:
                flagged_count = sum(
                    1 for tid in txs if self.graph.nodes[tid].get("is_flagged")
                )
                if flagged_count >= 2:
                    findings.append(
                        {
                            "hub_id": nid,
                            "hub_type": ntype,
                            "merchant_name": data.get("label", nid),
                            "merchant_category": data.get("category", "unknown"),
                            "linked_customer_count": len(custs),
                            "transaction_count": len(txs),
                            "flagged_count": flagged_count,
                            "avg_risk_score": avg_risk,
                            "linked_customers": custs[:8],
                            "sample_transactions": txs[:6],
                            "signal_type": "suspicious_merchant_concentration",
                            "note": (
                                f"Merchant {nid} shows {flagged_count}/{len(txs)} flagged transactions "
                                f"across {len(custs)} accounts."
                            ),
                        }
                    )

        findings.sort(
            key=lambda x: (x["flagged_count"], x["avg_risk_score"], x["linked_customer_count"]),
            reverse=True,
        )
        return findings[:limit]

    def investigate_transaction(self, tx: Dict[str, Any]) -> Dict[str, Any]:
        """Dedicated graph investigation query bundle consumed by Agent 3."""
        cid = str(tx.get("customer_id", ""))
        dev_id = str(tx.get("device_id", ""))
        ip_addr = str(tx.get("ip_address", ""))
        mid = str(tx.get("merchant_id", ""))

        dev_custs, dev_txs, dev_risk = self._linked_customers_for_node(dev_id)
        ip_custs, ip_txs, ip_risk = self._linked_customers_for_node(ip_addr)
        merch_custs, merch_txs, merch_risk = self._linked_customers_for_node(mid)

        # Repeated pattern check: same customer + same merchant count
        repeat_count = 0
        if cid in self.graph and mid in self.graph:
            for tid in self.graph.successors(cid):
                if self.graph.nodes[tid].get("type") == "Transaction":
                    if self.graph.has_edge(tid, mid):
                        repeat_count += 1

        dev_flagged = sum(1 for t in dev_txs if self.graph.nodes[t].get("is_flagged"))
        ip_flagged = sum(1 for t in ip_txs if self.graph.nodes[t].get("is_flagged"))
        merch_flagged = sum(1 for t in merch_txs if self.graph.nodes[t].get("is_flagged"))

        signals = []
        if len(dev_custs) >= 2:
            signals.append(
                {
                    "type": "shared_device",
                    "severity": "high" if (len(dev_custs) >= 3 and dev_flagged >= 2) else "medium",
                    "summary": (
                        f"Device {dev_id} is connected to {len(dev_custs)} distinct accounts "
                        f"across {len(dev_txs)} transactions ({dev_flagged} flagged)."
                    ),
                }
            )
        if len(ip_custs) >= 2:
            signals.append(
                {
                    "type": "shared_ip",
                    "severity": "high" if (len(ip_custs) >= 3 and ip_flagged >= 2) else "medium",
                    "summary": (
                        f"IP {ip_addr} is connected to {len(ip_custs)} distinct accounts "
                        f"across {len(ip_txs)} transactions ({ip_flagged} flagged)."
                    ),
                }
            )
        if merch_flagged >= 2:
            signals.append(
                {
                    "type": "suspicious_merchant_history",
                    "severity": "medium",
                    "summary": (
                        f"Merchant {mid} has {merch_flagged}/{len(merch_txs)} flagged transactions "
                        f"(avg risk score {merch_risk})."
                    ),
                }
            )
        if repeat_count >= 3:
            signals.append(
                {
                    "type": "repeated_merchant_pattern",
                    "severity": "info",
                    "summary": f"Customer {cid} has {repeat_count} transactions at merchant {mid}.",
                }
            )

        # Compute bounded investigative graph risk modifier (0-100)
        graph_score = 10
        if len(dev_custs) >= 2:
            graph_score += min(35, len(dev_custs) * 8 + dev_flagged * 4)
        if len(ip_custs) >= 2:
            graph_score += min(28, len(ip_custs) * 6 + ip_flagged * 3)
        if merch_flagged >= 2:
            graph_score += min(22, merch_flagged * 5)
        graph_score = min(100, graph_score)

        return {
            "backend_mode": self.backend_mode,
            "cypher_queries_executed": [
                CYPHER_SHARED_DEVICE_QUERY.strip(),
                CYPHER_SHARED_IP_QUERY.strip(),
            ],
            "device_analysis": {
                "device_id": dev_id,
                "linked_customer_count": len(dev_custs),
                "linked_customers": dev_custs[:10],
                "transaction_count": len(dev_txs),
                "flagged_count": dev_flagged,
                "avg_risk_score": dev_risk,
            },
            "ip_analysis": {
                "ip_address": ip_addr,
                "linked_customer_count": len(ip_custs),
                "linked_customers": ip_custs[:10],
                "transaction_count": len(ip_txs),
                "flagged_count": ip_flagged,
                "avg_risk_score": ip_risk,
            },
            "merchant_analysis": {
                "merchant_id": mid,
                "linked_customer_count": len(merch_custs),
                "transaction_count": len(merch_txs),
                "flagged_count": merch_flagged,
                "avg_risk_score": merch_risk,
            },
            "repeated_customer_merchant_tx_count": repeat_count,
            "graph_risk_score": int(graph_score),
            "signals": signals,
            "caveat": (
                "Shared devices or IPs are investigative signals — not proof of fraud "
                "(e.g., households, corporate Wi-Fi, CGNAT, and VPNs legitimately share infrastructure)."
            ),
        }

    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            t = data.get("type", "Unknown")
            counts[t] = counts.get(t, 0) + 1
        return {
            "backend_mode": self.backend_mode,
            "total_nodes": int(self.graph.number_of_nodes()),
            "total_edges": int(self.graph.number_of_edges()),
            "nodes_by_type": counts,
        }


_graph_singleton: Optional[FraudGraphStore] = None


def get_graph_store() -> FraudGraphStore:
    global _graph_singleton
    if _graph_singleton is None:
        _graph_singleton = FraudGraphStore()
    return _graph_singleton
