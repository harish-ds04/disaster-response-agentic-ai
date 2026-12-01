"""Deterministic resource allocation & route assignment supporting explainable planning."""

from __future__ import annotations

from disaster_response.geospatial import RoadNetwork
from disaster_response.schemas import (
    DeploymentRecommendation,
    GeoContext,
    GeoPoint,
    PrioritisedZone,
    ResourceType,
    ResponseResource,
)


def allocate_resources(
    geo_context: GeoContext,
    network: RoadNetwork,
    prioritised_zones: list[PrioritisedZone],
) -> tuple[list[DeploymentRecommendation], list[str]]:
    """Match available teams, medical units, engineering crews, and supplies to priority zones."""
    zone_by_id = {z.zone_id: z for z in geo_context.population_zones}
    available_pool: dict[str, int] = {
        r.resource_id: (r.quantity if r.available else 0) for r in geo_context.resources
    }
    resource_by_id: dict[str, ResponseResource] = {r.resource_id: r for r in geo_context.resources}

    recommendations: list[DeploymentRecommendation] = []
    unassigned_zones: list[str] = []
    rec_counter = 0

    for p_zone in sorted(prioritised_zones, key=lambda z: z.priority_rank):
        zone = zone_by_id.get(p_zone.zone_id)
        if zone is None:
            continue

        assigned_any = False
        desired_types: list[ResourceType] = p_zone.recommended_capabilities or [
            ResourceType.SAR_TEAM,
            ResourceType.SUPPLY_TRUCK,
        ]

        for req_type in desired_types:
            candidates: list[tuple[float, ResponseResource, list[str], list[GeoPoint], float]] = []
            for res_id, remaining in available_pool.items():
                if remaining <= 0:
                    continue
                res = resource_by_id[res_id]
                if res.resource_type != req_type:
                    continue
                route = network.build_route_option(
                    origin_id=res.resource_id,
                    origin_name=res.name,
                    start_node=res.home_node,
                    target_zone_id=zone.zone_id,
                    target_node=zone.nearest_node,
                )
                if route.reachable:
                    candidates.append(
                        (
                            route.estimated_minutes,
                            res,
                            route.route_nodes,
                            route.route_coords,
                            route.distance_m,
                        )
                    )

            if not candidates:
                continue

            candidates.sort(key=lambda item: item[0])
            eta_min, chosen_res, route_nodes, route_coords, dist_m = candidates[0]
            available_pool[chosen_res.resource_id] -= 1
            rec_counter += 1
            assigned_any = True

            avoided = (
                f" bypassing blocked segments ({', '.join(network.blocked_segments)})"
                if network.blocked_segments
                else ""
            )
            why = (
                f"Priority #{p_zone.priority_rank} ({zone.name}, "
                f"urgency {p_zone.urgency_score:.1f}/100): "
                f"{p_zone.rationale} Dispatched {chosen_res.name} via shortest passable route "
                f"({' -> '.join(route_nodes)}, {dist_m:.0f} m, ETA {eta_min:.1f} min){avoided}."
            )

            recommendations.append(
                DeploymentRecommendation(
                    recommendation_id=f"REC-{rec_counter:03d}",
                    priority_rank=p_zone.priority_rank,
                    resource_id=chosen_res.resource_id,
                    resource_name=chosen_res.name,
                    resource_type=chosen_res.resource_type,
                    target_zone_id=zone.zone_id,
                    target_zone_name=zone.name,
                    target_coord=zone.coord,
                    route_nodes=route_nodes,
                    route_coords=route_coords,
                    distance_m=dist_m,
                    eta_minutes=eta_min,
                    why=why,
                )
            )

        if not assigned_any:
            unassigned_zones.append(zone.zone_id)

    return recommendations, unassigned_zones
