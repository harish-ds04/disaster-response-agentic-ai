"""Deterministic synthetic disaster scenario generator for end-to-end runnable demos."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from disaster_response.georeference import enu_to_latlon, project_ground_to_pixel
from disaster_response.schemas import (
    CameraIntrinsics,
    CriticalFacility,
    DamageLevel,
    FacilityType,
    GeoContext,
    GeoPoint,
    GroundTruthObject,
    MissionMetadata,
    ObjectClass,
    PopulationZone,
    ResourceType,
    ResponseResource,
    RoadCondition,
    RoadSegment,
    UAVTelemetry,
)

# Synthetic disaster scenario center (Coastal River Basin sector)
SYNTHETIC_REF_LAT: float = 13.0827
SYNTHETIC_REF_LON: float = 80.2707

# BGR colors calibrated to the lightweight HSV contour detector and human readability
_BGR_STYLE: dict[ObjectClass, tuple[tuple[int, int, int], int, int]] = {
    ObjectClass.PERSON: ((15, 115, 250), 10, 12),  # Bright orange safety vest
    ObjectClass.VEHICLE: ((20, 215, 240), 26, 16),  # High-vis yellow rescue/civil vehicle
    ObjectClass.BUILDING: ((215, 195, 20), 48, 42),  # Intact cyan/teal roof
    ObjectClass.DAMAGED_BUILDING: ((50, 25, 215), 52, 44),  # Crimson damaged roof
    ObjectClass.BLOCKED_ROAD: ((220, 40, 200), 44, 20),  # Magenta barricade/debris
    ObjectClass.FLOODED_AREA: ((210, 80, 25), 76, 56),  # Deep blue flood zone
}


def _pt(east_m: float, north_m: float) -> GeoPoint:
    lat, lon = enu_to_latlon(east_m, north_m, SYNTHETIC_REF_LAT, SYNTHETIC_REF_LON)
    return GeoPoint(lat=round(lat, 7), lon=round(lon, 7))


def build_synthetic_geo_context() -> GeoContext:
    """Create a realistic synthetic road network, facilities, population zones, and resources."""
    nodes: dict[str, GeoPoint] = {
        "N_HUB": _pt(-260.0, -220.0),
        "N_HOSP": _pt(-240.0, 210.0),
        "N_DEPOT": _pt(260.0, -210.0),
        "N_CROSS_W": _pt(-120.0, 0.0),
        "N_CROSS_C": _pt(0.0, 10.0),
        "N_CROSS_E": _pt(140.0, 15.0),
        "N_ZONE_A": _pt(-65.0, 95.0),
        "N_ZONE_B": _pt(75.0, 85.0),
        "N_ZONE_C": _pt(35.0, -95.0),
    }

    def seg(
        sid: str,
        name: str,
        u: str,
        v: str,
        length_m: float,
        cond: RoadCondition,
        speed: float = 40.0,
    ) -> RoadSegment:
        return RoadSegment(
            segment_id=sid,
            name=name,
            start_node=u,
            end_node=v,
            start_coord=nodes[u],
            end_coord=nodes[v],
            length_m=length_m,
            condition=cond,
            travel_speed_kmh=speed,
        )

    roads = [
        seg("R1", "Harbor Arterial West", "N_HUB", "N_CROSS_W", 260.0, RoadCondition.OPEN, 45.0),
        seg(
            "R2",
            "Riverfront Causeway",
            "N_CROSS_W",
            "N_CROSS_C",
            125.0,
            RoadCondition.BLOCKED,
            10.0,
        ),
        seg("R3", "East Civic Avenue", "N_CROSS_C", "N_CROSS_E", 145.0, RoadCondition.OPEN, 35.0),
        seg("R4", "North Hospital Link", "N_HUB", "N_HOSP", 435.0, RoadCondition.OPEN, 50.0),
        seg("R5", "Hospital Bypass", "N_HOSP", "N_ZONE_A", 210.0, RoadCondition.OPEN, 40.0),
        seg(
            "R6",
            "Market Street North",
            "N_CROSS_W",
            "N_ZONE_A",
            110.0,
            RoadCondition.PARTIALLY_BLOCKED,
            18.0,
        ),
        seg("R7", "Bridge Lane", "N_ZONE_A", "N_ZONE_B", 142.0, RoadCondition.OPEN, 35.0),
        seg("R8", "East Sector Spur", "N_CROSS_E", "N_ZONE_B", 95.0, RoadCondition.OPEN, 38.0),
        seg("R9", "South Basin Road", "N_HUB", "N_ZONE_C", 320.0, RoadCondition.OPEN, 42.0),
        seg("R10", "Floodplain Cutoff", "N_ZONE_C", "N_CROSS_C", 112.0, RoadCondition.FLOODED, 8.0),
        seg("R11", "Depot Perimeter Road", "N_DEPOT", "N_CROSS_E", 255.0, RoadCondition.OPEN, 45.0),
        seg("R12", "Depot South Corridor", "N_DEPOT", "N_ZONE_C", 255.0, RoadCondition.OPEN, 42.0),
    ]

    facilities = [
        CriticalFacility(
            facility_id="FAC_HOSP_1",
            name="Metro General Trauma Hospital",
            facility_type=FacilityType.HOSPITAL,
            nearest_node="N_HOSP",
            coord=nodes["N_HOSP"],
            capacity=450,
            operational=True,
        ),
        CriticalFacility(
            facility_id="FAC_SHELTER_1",
            name="Westside High School Shelter",
            facility_type=FacilityType.SHELTER,
            nearest_node="N_HUB",
            coord=nodes["N_HUB"],
            capacity=800,
            operational=True,
        ),
        CriticalFacility(
            facility_id="FAC_DEPOT_1",
            name="East Logistics & Relief Depot",
            facility_type=FacilityType.DEPOT,
            nearest_node="N_DEPOT",
            coord=nodes["N_DEPOT"],
            capacity=1200,
            operational=True,
        ),
    ]

    resources = [
        ResponseResource(
            resource_id="RES_SAR_1",
            name="Urban Search & Rescue Alpha",
            resource_type=ResourceType.SAR_TEAM,
            quantity=1,
            home_node="N_HUB",
            coord=nodes["N_HUB"],
        ),
        ResponseResource(
            resource_id="RES_MED_1",
            name="Mobile Trauma Medical Unit",
            resource_type=ResourceType.MEDICAL_UNIT,
            quantity=1,
            home_node="N_HOSP",
            coord=nodes["N_HOSP"],
        ),
        ResponseResource(
            resource_id="RES_ENG_1",
            name="Heavy Debris & Road Clearing Crew",
            resource_type=ResourceType.ENGINEERING_CREW,
            quantity=1,
            home_node="N_DEPOT",
            coord=nodes["N_DEPOT"],
        ),
        ResponseResource(
            resource_id="RES_SUP_1",
            name="Emergency Water & Medical Convoy",
            resource_type=ResourceType.SUPPLY_TRUCK,
            quantity=2,
            home_node="N_DEPOT",
            coord=nodes["N_DEPOT"],
        ),
    ]

    population_zones = [
        PopulationZone(
            zone_id="ZONE_A",
            name="Old Harbor Residential Block",
            nearest_node="N_ZONE_A",
            coord=nodes["N_ZONE_A"],
            estimated_population=1850,
            vulnerability_index=0.86,
        ),
        PopulationZone(
            zone_id="ZONE_B",
            name="Riverside Industrial & Transit Hub",
            nearest_node="N_ZONE_B",
            coord=nodes["N_ZONE_B"],
            estimated_population=920,
            vulnerability_index=0.64,
        ),
        PopulationZone(
            zone_id="ZONE_C",
            name="Lowland Canal Ward",
            nearest_node="N_ZONE_C",
            coord=nodes["N_ZONE_C"],
            estimated_population=1400,
            vulnerability_index=0.78,
        ),
    ]

    return GeoContext(
        area_name="Coastal River Basin - Synthetic Exercise",
        center=GeoPoint(lat=SYNTHETIC_REF_LAT, lon=SYNTHETIC_REF_LON),
        road_segments=roads,
        facilities=facilities,
        resources=resources,
        population_zones=population_zones,
    )


def generate_synthetic_mission(
    output_dir: Path,
    num_frames: int = 36,
    fps: float = 10.0,
    seed: int = 42,
) -> tuple[Path, Path, MissionMetadata]:
    """Generate a synthetic UAV video + telemetry/GIS JSON bundle and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    intrinsics = CameraIntrinsics(
        fx=680.0,
        fy=680.0,
        cx=480.0,
        cy=300.0,
        width=960,
        height=600,
        k1=-0.02,
        k2=0.005,
        p1=0.0,
        p2=0.0,
        k3=0.0,
    )

    geo_context = build_synthetic_geo_context()

    # Ground objects placed around Zone A, Zone B, Zone C, and blocked Riverfront Causeway
    static_objects: list[tuple[str, ObjectClass, DamageLevel, float, float]] = [
        ("GT_BLDG_1", ObjectClass.DAMAGED_BUILDING, DamageLevel.SEVERE, -68.0, 98.0),
        ("GT_BLDG_2", ObjectClass.DAMAGED_BUILDING, DamageLevel.DESTROYED, -52.0, 88.0),
        ("GT_BLDG_3", ObjectClass.BUILDING, DamageLevel.NONE, -88.0, 108.0),
        ("GT_PERSON_1", ObjectClass.PERSON, DamageLevel.NONE, -58.0, 104.0),
        ("GT_PERSON_2", ObjectClass.PERSON, DamageLevel.NONE, -45.0, 92.0),
        ("GT_VEH_1", ObjectClass.VEHICLE, DamageLevel.MINOR, -75.0, 74.0),
        ("GT_ROAD_1", ObjectClass.BLOCKED_ROAD, DamageLevel.SEVERE, -40.0, 6.0),
        ("GT_BLDG_4", ObjectClass.DAMAGED_BUILDING, DamageLevel.MODERATE, 72.0, 82.0),
        ("GT_PERSON_3", ObjectClass.PERSON, DamageLevel.NONE, 82.0, 90.0),
        ("GT_VEH_2", ObjectClass.VEHICLE, DamageLevel.MINOR, 60.0, 72.0),
        ("GT_FLOOD_1", ObjectClass.FLOODED_AREA, DamageLevel.MODERATE, 28.0, -78.0),
        ("GT_BLDG_5", ObjectClass.DAMAGED_BUILDING, DamageLevel.SEVERE, 42.0, -96.0),
        ("GT_PERSON_4", ObjectClass.PERSON, DamageLevel.NONE, 48.0, -88.0),
    ]

    video_path = output_dir / "synthetic_uav_mission.avi"
    metadata_path = output_dir / "synthetic_mission_metadata.json"

    fourcc = cv2.VideoWriter.fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (intrinsics.width, intrinsics.height))
    if not writer.isOpened():
        raise RuntimeError("Failed to open VideoWriter for synthetic mission generation")

    start_time = datetime(2026, 12, 1, 8, 30, 0, tzinfo=UTC)
    telemetry_list: list[UAVTelemetry] = []
    ground_truth_list: list[GroundTruthObject] = []

    try:
        for idx in range(num_frames):
            t_norm = idx / max(1, num_frames - 1)
            # UAV sweeps smoothly across Zone A -> Zone B -> Zone C with mild oblique pitch
            uav_east = -75.0 + 160.0 * math.sin(t_norm * math.pi * 0.85)
            uav_north = 105.0 - 205.0 * t_norm
            alt_m = 135.0 + 6.0 * math.sin(t_norm * math.pi)
            yaw_deg = 12.0 * math.sin(t_norm * math.pi)
            pitch_deg = 6.0
            roll_deg = 2.0 * math.cos(t_norm * math.pi)

            true_lat, true_lon = enu_to_latlon(
                uav_east, uav_north, SYNTHETIC_REF_LAT, SYNTHETIC_REF_LON
            )
            true_tel = UAVTelemetry(
                frame_index=idx,
                timestamp_iso=(start_time + timedelta(seconds=idx / fps)).isoformat(),
                lat=true_lat,
                lon=true_lon,
                alt_m=alt_m,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
            )

            # Measured telemetry includes realistic GNSS (~1.2 m) + IMU (~0.4 deg) noise
            noisy_east = uav_east + float(rng.normal(0.0, 1.1))
            noisy_north = uav_north + float(rng.normal(0.0, 1.1))
            noisy_lat, noisy_lon = enu_to_latlon(
                noisy_east, noisy_north, SYNTHETIC_REF_LAT, SYNTHETIC_REF_LON
            )
            measured_tel = UAVTelemetry(
                frame_index=idx,
                timestamp_iso=true_tel.timestamp_iso,
                lat=round(noisy_lat, 7),
                lon=round(noisy_lon, 7),
                alt_m=round(alt_m + float(rng.normal(0.0, 0.8)), 2),
                yaw_deg=round(yaw_deg + float(rng.normal(0.0, 0.4)), 2),
                pitch_deg=round(pitch_deg + float(rng.normal(0.0, 0.3)), 2),
                roll_deg=round(roll_deg + float(rng.normal(0.0, 0.3)), 2),
            )
            telemetry_list.append(measured_tel)

            # Render synthetic aerial terrain backdrop (muted olive/gray urban grid)
            frame = np.full((intrinsics.height, intrinsics.width, 3), (78, 86, 74), dtype=np.uint8)
            # Draw subtle synthetic street lines relative to frame motion
            for gx in range(-200, 250, 60):
                p1 = project_ground_to_pixel(
                    *enu_to_latlon(gx, -220.0, SYNTHETIC_REF_LAT, SYNTHETIC_REF_LON),
                    true_tel,
                    intrinsics,
                )
                p2 = project_ground_to_pixel(
                    *enu_to_latlon(gx, 220.0, SYNTHETIC_REF_LAT, SYNTHETIC_REF_LON),
                    true_tel,
                    intrinsics,
                )
                if p1 and p2:
                    cv2.line(
                        frame,
                        (int(p1[0]), int(p1[1])),
                        (int(p2[0]), int(p2[1])),
                        (96, 102, 98),
                        10,
                    )

            for gt_id, obj_cls, dmg, obj_e, obj_n in static_objects:
                obj_lat, obj_lon = enu_to_latlon(obj_e, obj_n, SYNTHETIC_REF_LAT, SYNTHETIC_REF_LON)
                px = project_ground_to_pixel(obj_lat, obj_lon, true_tel, intrinsics)
                if px is None:
                    continue
                u, v = px
                if 20 <= u <= intrinsics.width - 20 and 20 <= v <= intrinsics.height - 20:
                    bgr, box_w, box_h = _BGR_STYLE[obj_cls]
                    x1 = int(u - box_w / 2)
                    y1 = int(v - box_h / 2)
                    x2 = int(u + box_w / 2)
                    y2 = int(v + box_h / 2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)
                    ground_truth_list.append(
                        GroundTruthObject(
                            gt_id=gt_id,
                            frame_index=idx,
                            object_class=obj_cls,
                            true_lat=round(obj_lat, 7),
                            true_lon=round(obj_lon, 7),
                            damage_level=dmg,
                        )
                    )

            # HUD telemetry stamp in corner
            cv2.putText(
                frame,
                f"SYNTHETIC UAV | F:{idx:03d} ALT:{measured_tel.alt_m:.1f}m",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (235, 240, 235),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()

    metadata = MissionMetadata(
        mission_id="SYNTH-DISASTER-001",
        intrinsics=intrinsics,
        telemetry=telemetry_list,
        geo_context=geo_context,
        ground_truth=ground_truth_list,
    )
    metadata_path.write_text(
        json.dumps(metadata.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return video_path, metadata_path, metadata
