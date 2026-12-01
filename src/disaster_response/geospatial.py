"""Geospatial reasoning: cached road graph, hazard-aware accessibility, and Dijkstra routing."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

from disaster_response.georeference import haversine_distance_m
from disaster_response.schemas import (
    FacilityStatus,
    GeoContext,
    GeoPoint,
    GeoreferencedDetection,
    ObjectClass,
    RoadCondition,
    RoadSegment,
    RouteOption,
)

# Minimum distance (m) from a detected blocked_road/flooded_area to dynamically mark a road degraded
_HAZARD_ROAD_PROXIMITY_M: float = 45.0
_PARTIAL_BLOCK_SPEED_PENALTY: float = 0.45
_FLOOD_SPEED_PENALTY: float = 0.25


@dataclass(frozen=True)
class GraphEdge:
    """Directed weighted edge in the road network."""

    segment_id: str
    target_node: str
    length_m: float
    travel_minutes: float
    condition: RoadCondition


class RoadNetwork:
    """In-memory bidirectional road network supporting dynamic hazard updates."""

    def __init__(self, geo_context: GeoContext, detections: list[GeoreferencedDetection]) -> None:
        self._geo_context = geo_context
        self._node_coords: dict[str, GeoPoint] = {}
        self._adj: dict[str, list[GraphEdge]] = {}
        self._blocked_segments: list[str] = []
        self._effective_segments: list[RoadSegment] = []
        self._route_cache: dict[tuple[str, str], tuple[bool, tuple[str, ...], float, float]] = {}

        self._build_graph(detections)

    @property
    def blocked_segments(self) -> list[str]:
        """Return IDs of segments currently impassable due to blockages or flooding."""
        return list(self._blocked_segments)

    @property
    def effective_segments(self) -> list[RoadSegment]:
        """Return road segments after applying detection-derived hazard status."""
        return list(self._effective_segments)

    def _build_graph(self, detections: list[GeoreferencedDetection]) -> None:
        hazard_points = [
            det
            for det in detections
            if det.object_class
            in (ObjectClass.BLOCKED_ROAD, ObjectClass.FLOODED_AREA, ObjectClass.DEBRIS)
        ]

        for seg in self._geo_context.road_segments:
            self._node_coords[seg.start_node] = seg.start_coord
            self._node_coords[seg.end_node] = seg.end_coord

            eff_condition = seg.condition
            mid_lat = (seg.start_coord.lat + seg.end_coord.lat) / 2.0
            mid_lon = (seg.start_coord.lon + seg.end_coord.lon) / 2.0

            for hazard in hazard_points:
                dist_mid = haversine_distance_m(mid_lat, mid_lon, hazard.lat, hazard.lon)
                dist_start = haversine_distance_m(
                    seg.start_coord.lat, seg.start_coord.lon, hazard.lat, hazard.lon
                )
                dist_end = haversine_distance_m(
                    seg.end_coord.lat, seg.end_coord.lon, hazard.lat, hazard.lon
                )
                if min(dist_mid, dist_start, dist_end) <= _HAZARD_ROAD_PROXIMITY_M:
                    if hazard.object_class == ObjectClass.BLOCKED_ROAD:
                        eff_condition = RoadCondition.BLOCKED
                    elif (
                        hazard.object_class == ObjectClass.FLOODED_AREA
                        and eff_condition != RoadCondition.BLOCKED
                    ):
                        eff_condition = RoadCondition.FLOODED
                    elif (
                        hazard.object_class == ObjectClass.DEBRIS
                        and eff_condition == RoadCondition.OPEN
                    ):
                        eff_condition = RoadCondition.PARTIALLY_BLOCKED

            updated_seg = seg.model_copy(update={"condition": eff_condition})
            self._effective_segments.append(updated_seg)

            if eff_condition == RoadCondition.BLOCKED:
                self._blocked_segments.append(seg.segment_id)
                continue

            speed_kmh = seg.travel_speed_kmh
            if eff_condition == RoadCondition.PARTIALLY_BLOCKED:
                speed_kmh *= _PARTIAL_BLOCK_SPEED_PENALTY
            elif eff_condition == RoadCondition.FLOODED:
                speed_kmh *= _FLOOD_SPEED_PENALTY
                self._blocked_segments.append(seg.segment_id)
                continue

            speed_m_per_min = max(50.0, (speed_kmh * 1000.0) / 60.0)
            minutes = seg.length_m / speed_m_per_min

            self._adj.setdefault(seg.start_node, []).append(
                GraphEdge(seg.segment_id, seg.end_node, seg.length_m, minutes, eff_condition)
            )
            self._adj.setdefault(seg.end_node, []).append(
                GraphEdge(seg.segment_id, seg.start_node, seg.length_m, minutes, eff_condition)
            )

    def shortest_route(
        self,
        start_node: str,
        target_node: str,
    ) -> tuple[bool, tuple[str, ...], float, float]:
        """Compute minimum-travel-time accessible path via Dijkstra (cached per node pair)."""
        cache_key = (start_node, target_node)
        if cache_key in self._route_cache:
            return self._route_cache[cache_key]

        if start_node == target_node and start_node in self._node_coords:
            result: tuple[bool, tuple[str, ...], float, float] = (True, (start_node,), 0.0, 0.0)
            self._route_cache[cache_key] = result
            return result

        dist_min: dict[str, float] = {start_node: 0.0}
        dist_m: dict[str, float] = {start_node: 0.0}
        prev: dict[str, str] = {}
        heap: list[tuple[float, str]] = [(0.0, start_node)]

        while heap:
            cur_min, node = heapq.heappop(heap)
            if node == target_node:
                path: list[str] = [target_node]
                while path[-1] != start_node:
                    path.append(prev[path[-1]])
                path.reverse()
                result = (True, tuple(path), round(dist_m[target_node], 1), round(cur_min, 2))
                self._route_cache[cache_key] = result
                return result

            if cur_min > dist_min.get(node, float("inf")):
                continue

            for edge in self._adj.get(node, ()):
                cand_min = cur_min + edge.travel_minutes
                if cand_min < dist_min.get(edge.target_node, float("inf")):
                    dist_min[edge.target_node] = cand_min
                    dist_m[edge.target_node] = dist_m[node] + edge.length_m
                    prev[edge.target_node] = node
                    heapq.heappush(heap, (cand_min, edge.target_node))

        result = (False, (), 0.0, 0.0)
        self._route_cache[cache_key] = result
        return result

    def build_route_option(
        self,
        origin_id: str,
        origin_name: str,
        start_node: str,
        target_zone_id: str,
        target_node: str,
    ) -> RouteOption:
        """Return full RouteOption with WGS84 coordinates for map rendering."""
        reachable, nodes, distance_m, eta_minutes = self.shortest_route(start_node, target_node)
        coords = [self._node_coords[n] for n in nodes if n in self._node_coords]
        return RouteOption(
            origin_id=origin_id,
            origin_name=origin_name,
            target_zone_id=target_zone_id,
            reachable=reachable,
            route_nodes=list(nodes),
            route_coords=coords,
            distance_m=distance_m,
            estimated_minutes=eta_minutes,
            blocked_segments_avoided=self.blocked_segments,
        )


def compute_facility_statuses(
    geo_context: GeoContext,
) -> list[FacilityStatus]:
    """Compute proximity of each critical facility to the nearest populated disaster zone."""
    statuses: list[FacilityStatus] = []
    for fac in geo_context.facilities:
        nearest_dist = min(
            haversine_distance_m(fac.coord.lat, fac.coord.lon, z.coord.lat, z.coord.lon)
            for z in geo_context.population_zones
        )
        statuses.append(
            FacilityStatus(
                facility_id=fac.facility_id,
                name=fac.name,
                facility_type=fac.facility_type,
                operational=fac.operational,
                nearest_affected_zone_distance_m=round(nearest_dist, 1),
            )
        )
    return statuses
