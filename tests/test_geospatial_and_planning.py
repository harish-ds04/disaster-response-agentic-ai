"""Geospatial routing, hazard blocking, and resource allocation tests."""

from __future__ import annotations

from disaster_response.georeference import enu_to_latlon
from disaster_response.geospatial import RoadNetwork
from disaster_response.planning import allocate_resources
from disaster_response.schemas import (
    BoundingBox,
    DamageLevel,
    GeoreferencedDetection,
    ObjectClass,
    PrioritisedZone,
    ResourceType,
)
from disaster_response.synthetic_data import (
    SYNTHETIC_REF_LAT,
    SYNTHETIC_REF_LON,
    build_synthetic_geo_context,
)


def test_road_network_avoids_blocked_and_detected_hazards() -> None:
    geo = build_synthetic_geo_context()
    # Place a detected blocked_road directly near R3 midpoint (between N_CROSS_C and N_CROSS_E)
    haz_lat, haz_lon = enu_to_latlon(70.0, 12.5, SYNTHETIC_REF_LAT, SYNTHETIC_REF_LON)
    hazard_det = GeoreferencedDetection(
        detection_id="haz-1",
        frame_index=0,
        timestamp_iso="2026-12-01T08:30:00Z",
        object_class=ObjectClass.BLOCKED_ROAD,
        confidence=0.95,
        bbox=BoundingBox(x1=10, y1=10, x2=40, y2=30),
        lat=haz_lat,
        lon=haz_lon,
        ground_east_m=70.0,
        ground_north_m=12.5,
        damage_level=DamageLevel.SEVERE,
        damage_score=0.8,
        detector_source="test",
    )

    network = RoadNetwork(geo_context=geo, detections=[hazard_det])
    # R2 (blocked), R10 (flooded), and R3 (detected hazard) should all be impassable
    assert "R2" in network.blocked_segments
    assert "R10" in network.blocked_segments
    assert "R3" in network.blocked_segments

    # Depot (N_DEPOT) must still reach ZONE_A (N_ZONE_A) via N_CROSS_E -> N_ZONE_B -> N_ZONE_A
    route = network.build_route_option("RES_ENG_1", "Eng", "N_DEPOT", "ZONE_A", "N_ZONE_A")
    assert route.reachable is True
    assert route.route_nodes == ["N_DEPOT", "N_CROSS_E", "N_ZONE_B", "N_ZONE_A"]
    assert route.distance_m > 0.0
    assert route.estimated_minutes > 0.0


def test_resource_allocation_produces_explainable_recommendations() -> None:
    geo = build_synthetic_geo_context()
    network = RoadNetwork(geo_context=geo, detections=[])
    priorities = [
        PrioritisedZone(
            zone_id="ZONE_A",
            zone_name="Old Harbor Residential Block",
            priority_rank=1,
            urgency_score=91.5,
            recommended_capabilities=[ResourceType.SAR_TEAM, ResourceType.MEDICAL_UNIT],
            rationale="2 people and 2 damaged buildings.",
        ),
        PrioritisedZone(
            zone_id="ZONE_C",
            zone_name="Lowland Canal Ward",
            priority_rank=2,
            urgency_score=74.0,
            recommended_capabilities=[ResourceType.SUPPLY_TRUCK],
            rationale="Flooded access corridor.",
        ),
    ]
    recs, unassigned = allocate_resources(geo, network, priorities)
    assert unassigned == []
    assert len(recs) == 3
    assert recs[0].resource_type == ResourceType.SAR_TEAM
    assert "Priority #1" in recs[0].why
    assert "ETA" in recs[0].why
