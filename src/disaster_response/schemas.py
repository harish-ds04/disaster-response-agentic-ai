"""Strict Pydantic v2 schemas for ingestion, georeferencing, agents, and planning."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base schema rejecting unexpected fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ObjectClass(StrEnum):
    """Supported object and hazard classes."""

    PERSON = "person"
    VEHICLE = "vehicle"
    BUILDING = "building"
    DAMAGED_BUILDING = "damaged_building"
    BLOCKED_ROAD = "blocked_road"
    FLOODED_AREA = "flooded_area"
    DEBRIS = "debris"


class DamageLevel(StrEnum):
    """Standardized structural/infrastructure damage scale."""

    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"
    DESTROYED = "destroyed"


class RoadCondition(StrEnum):
    """Road passability states."""

    OPEN = "open"
    PARTIALLY_BLOCKED = "partially_blocked"
    BLOCKED = "blocked"
    FLOODED = "flooded"


class FacilityType(StrEnum):
    """Critical emergency infrastructure types."""

    HOSPITAL = "hospital"
    SHELTER = "shelter"
    FIRE_STATION = "fire_station"
    DEPOT = "depot"
    HELIPAD = "helipad"


class ResourceType(StrEnum):
    """Deployable response units and supplies."""

    SAR_TEAM = "sar_team"
    MEDICAL_UNIT = "medical_unit"
    ENGINEERING_CREW = "engineering_crew"
    SUPPLY_TRUCK = "supply_truck"


class BoundingBox(StrictModel):
    """2D image pixel bounding box."""

    x1: float = Field(ge=0.0, le=7680.0)
    y1: float = Field(ge=0.0, le=4320.0)
    x2: float = Field(ge=0.0, le=7680.0)
    y2: float = Field(ge=0.0, le=4320.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> BoundingBox:
        """Ensure box has positive width and height."""
        if self.x2 <= self.x1:
            raise ValueError("BoundingBox requires x2 > x1")
        if self.y2 <= self.y1:
            raise ValueError("BoundingBox requires y2 > y1")
        return self

    @property
    def center_x(self) -> float:
        """Return horizontal center in pixels."""
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        """Return vertical center in pixels."""
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        """Return pixel area of the bounding box."""
        return (self.x2 - self.x1) * (self.y2 - self.y1)


class CameraIntrinsics(StrictModel):
    """Pinhole camera intrinsic matrix and optional Brown-Conrady distortion coefficients."""

    fx: float = Field(gt=0.0, le=50000.0)
    fy: float = Field(gt=0.0, le=50000.0)
    cx: float = Field(ge=0.0, le=7680.0)
    cy: float = Field(ge=0.0, le=4320.0)
    width: int = Field(gt=0, le=7680)
    height: int = Field(gt=0, le=4320)
    k1: float = Field(default=0.0, ge=-2.0, le=2.0)
    k2: float = Field(default=0.0, ge=-2.0, le=2.0)
    p1: float = Field(default=0.0, ge=-1.0, le=1.0)
    p2: float = Field(default=0.0, ge=-1.0, le=1.0)
    k3: float = Field(default=0.0, ge=-2.0, le=2.0)


class UAVTelemetry(StrictModel):
    """Per-frame UAV GNSS position and camera orientation angles."""

    frame_index: int = Field(ge=0, le=100_000)
    timestamp_iso: str = Field(min_length=10, max_length=64)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    alt_m: float = Field(ge=2.0, le=5000.0)
    # Convention: yaw_deg clockwise from North (0=North, 90=East);
    # pitch_deg tilt away from nadir along camera forward axis (-80..80, 0=nadir);
    # roll_deg camera bank angle (-80..80, 0=level).
    yaw_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    pitch_deg: float = Field(default=0.0, ge=-80.0, le=80.0)
    roll_deg: float = Field(default=0.0, ge=-80.0, le=80.0)


class GeoPoint(StrictModel):
    """WGS84 geographic coordinate."""

    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)


class RawDetection(StrictModel):
    """Object detection in image pixel coordinates prior to georeferencing."""

    detection_id: str = Field(min_length=1, max_length=64)
    frame_index: int = Field(ge=0)
    timestamp_iso: str = Field(min_length=10, max_length=64)
    object_class: ObjectClass
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    damage_hint: DamageLevel = DamageLevel.NONE
    detector_source: str = Field(min_length=1, max_length=64)


class GeoreferencedDetection(StrictModel):
    """Detection projected onto WGS84 ground coordinates with damage assessment."""

    detection_id: str = Field(min_length=1, max_length=64)
    frame_index: int = Field(ge=0)
    timestamp_iso: str = Field(min_length=10, max_length=64)
    object_class: ObjectClass
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    ground_east_m: float
    ground_north_m: float
    damage_level: DamageLevel
    damage_score: float = Field(ge=0.0, le=1.0)
    detector_source: str = Field(min_length=1, max_length=64)


class RoadSegment(StrictModel):
    """Graph edge representing a road segment with condition and traversal speed."""

    segment_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    start_node: str = Field(min_length=1, max_length=64)
    end_node: str = Field(min_length=1, max_length=64)
    start_coord: GeoPoint
    end_coord: GeoPoint
    length_m: float = Field(gt=0.0, le=200_000.0)
    condition: RoadCondition = RoadCondition.OPEN
    travel_speed_kmh: float = Field(gt=0.0, le=150.0, default=40.0)


class CriticalFacility(StrictModel):
    """Hospital, shelter, fire station, depot, or helipad."""

    facility_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    facility_type: FacilityType
    nearest_node: str = Field(min_length=1, max_length=64)
    coord: GeoPoint
    capacity: int = Field(gt=0, le=100_000)
    operational: bool = True


class ResponseResource(StrictModel):
    """Available emergency team, medical unit, engineering crew, or supply vehicle."""

    resource_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    resource_type: ResourceType
    quantity: int = Field(ge=1, le=500)
    home_node: str = Field(min_length=1, max_length=64)
    coord: GeoPoint
    available: bool = True


class PopulationZone(StrictModel):
    """Residential or populated sector with exposure estimate."""

    zone_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    nearest_node: str = Field(min_length=1, max_length=64)
    coord: GeoPoint
    estimated_population: int = Field(ge=0, le=10_000_000)
    vulnerability_index: float = Field(ge=0.0, le=1.0)


class GeoContext(StrictModel):
    """Full geographic and resource context for a disaster area."""

    area_name: str = Field(min_length=1, max_length=120)
    center: GeoPoint
    road_segments: list[RoadSegment] = Field(min_length=1, max_length=500)
    facilities: list[CriticalFacility] = Field(min_length=1, max_length=200)
    resources: list[ResponseResource] = Field(min_length=1, max_length=200)
    population_zones: list[PopulationZone] = Field(min_length=1, max_length=200)


class GroundTruthObject(StrictModel):
    """Synthetic ground-truth target used to evaluate georeferencing accuracy."""

    gt_id: str = Field(min_length=1, max_length=64)
    frame_index: int = Field(ge=0)
    object_class: ObjectClass
    true_lat: float = Field(ge=-90.0, le=90.0)
    true_lon: float = Field(ge=-180.0, le=180.0)
    damage_level: DamageLevel = DamageLevel.NONE


class MissionMetadata(StrictModel):
    """Complete telemetry and GIS bundle accompanying a UAV video."""

    mission_id: str = Field(min_length=1, max_length=64)
    intrinsics: CameraIntrinsics
    telemetry: list[UAVTelemetry] = Field(min_length=1, max_length=1000)
    geo_context: GeoContext
    ground_truth: list[GroundTruthObject] = Field(default_factory=list, max_length=5000)


# --- Agent Input / Output Schemas ---


class ImageInterpretationReport(StrictModel):
    """Output from ImageInterpreterAgent."""

    agent_name: str = "ImageInterpreterAgent"
    reasoning_backend: str
    frames_analyzed: int = Field(ge=0)
    total_detections: int = Field(ge=0)
    class_counts: dict[str, int]
    key_observations: list[str]
    confidence_summary: str


class ZoneDamageSummary(StrictModel):
    """Aggregated damage status for one populated/affected zone."""

    zone_id: str
    zone_name: str
    affected_people_count: int = Field(ge=0)
    damaged_buildings_count: int = Field(ge=0)
    blocked_roads_count: int = Field(ge=0)
    flood_detections_count: int = Field(ge=0)
    mean_damage_score: float = Field(ge=0.0, le=1.0)
    max_damage_level: DamageLevel
    explanation: str


class DamageAnalysisReport(StrictModel):
    """Output from DamageAnalystAgent."""

    agent_name: str = "DamageAnalystAgent"
    reasoning_backend: str
    overall_severity: DamageLevel
    zone_summaries: list[ZoneDamageSummary]
    infrastructure_impacts: list[str]
    narrative: str


class RouteOption(StrictModel):
    """Computed accessible route from a resource/facility to a target zone."""

    origin_id: str
    origin_name: str
    target_zone_id: str
    reachable: bool
    route_nodes: list[str]
    route_coords: list[GeoPoint]
    distance_m: float = Field(ge=0.0)
    estimated_minutes: float = Field(ge=0.0)
    blocked_segments_avoided: list[str]


class FacilityStatus(StrictModel):
    """Accessibility summary for a critical facility."""

    facility_id: str
    name: str
    facility_type: FacilityType
    operational: bool
    nearest_affected_zone_distance_m: float = Field(ge=0.0)


class SpatialReasoningReport(StrictModel):
    """Output from SpatialReasonerAgent."""

    agent_name: str = "SpatialReasonerAgent"
    reasoning_backend: str
    accessible_routes: list[RouteOption]
    facility_statuses: list[FacilityStatus]
    impassable_segments: list[str]
    spatial_summary: str


class PrioritisedZone(StrictModel):
    """Ranked emergency response priority for an affected sector."""

    zone_id: str
    zone_name: str
    priority_rank: int = Field(ge=1)
    urgency_score: float = Field(ge=0.0, le=100.0)
    recommended_capabilities: list[ResourceType]
    rationale: str


class PrioritisationReport(StrictModel):
    """Output from PrioritiserAgent."""

    agent_name: str = "PrioritiserAgent"
    reasoning_backend: str
    prioritised_zones: list[PrioritisedZone]
    triage_rationale: str


class DeploymentRecommendation(StrictModel):
    """Actionable dispatch recommendation with explicit human-readable 'why'."""

    recommendation_id: str
    priority_rank: int = Field(ge=1)
    resource_id: str
    resource_name: str
    resource_type: ResourceType
    target_zone_id: str
    target_zone_name: str
    target_coord: GeoPoint
    route_nodes: list[str]
    route_coords: list[GeoPoint]
    distance_m: float = Field(ge=0.0)
    eta_minutes: float = Field(ge=0.0)
    why: str = Field(min_length=5, max_length=1000)


class ResponsePlanReport(StrictModel):
    """Output from ResponsePlannerAgent."""

    agent_name: str = "ResponsePlannerAgent"
    reasoning_backend: str
    recommendations: list[DeploymentRecommendation]
    unassigned_zones: list[str]
    executive_summary: str


class ObjectGeoError(StrictModel):
    """Single detection-to-ground-truth error sample."""

    detection_id: str
    gt_id: str
    object_class: ObjectClass
    error_m: float = Field(ge=0.0)


class GeoreferenceEvalReport(StrictModel):
    """Evaluation summary against the 10 m target positional error."""

    evaluated_on_synthetic_gt: bool = True
    total_ground_truth: int = Field(ge=0)
    total_matched: int = Field(ge=0)
    unmatched_gt: int = Field(ge=0)
    mean_error_m: float = Field(ge=0.0)
    median_error_m: float = Field(ge=0.0)
    max_error_m: float = Field(ge=0.0)
    rmse_m: float = Field(ge=0.0)
    target_threshold_m: float = Field(default=10.0, gt=0.0)
    passed: bool
    assumptions: list[str]
    per_object_errors: list[ObjectGeoError]


class PipelineArtifacts(StrictModel):
    """Paths/URLs for generated output files."""

    geojson_url: str
    csv_url: str
    annotated_video_url: str
    recommendations_url: str
    eval_report_url: str


class PipelineResult(StrictModel):
    """Complete end-to-end assessment result returned to UI and API clients."""

    run_id: str
    mission_id: str
    area_name: str
    frames_total: int
    frames_processed: int
    detector_used: str
    reasoning_backend: str
    detections: list[GeoreferencedDetection]
    geo_context: GeoContext
    image_report: ImageInterpretationReport
    damage_report: DamageAnalysisReport
    spatial_report: SpatialReasoningReport
    prioritisation_report: PrioritisationReport
    response_plan: ResponsePlanReport
    georef_eval: GeoreferenceEvalReport
    artifacts: PipelineArtifacts
