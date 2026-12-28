import { useEffect, useRef, useState } from "react";
import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import { LEVEL, type Level, type Segments, type SuscCells } from "./api";

interface Props {
  segments: Segments | null;
  levels: Record<string, Level>;
  routeIds: Set<string>;
  selected: string | null;
  focus: { id: string; n: number } | null;
  susc: SuscCells | null;
  showSusc: boolean;
  onSelect: (id: string | null) => void;
}

// ImageryLayer.errorEvent exists at runtime but is missing from Cesium 1.124's typings
const onLayerError = (layer: Cesium.ImageryLayer, fn: () => void) =>
  (layer as unknown as { errorEvent: Cesium.Event }).errorEvent.addEventListener(fn);

const ESRI_ELEVATION = "https://elevation3d.arcgis.com/arcgis/rest/services/WorldElevation3D/Terrain3D/ImageServer";

export default function MapView({ segments, levels, routeIds, selected, focus, susc, showSusc, onSelect }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<Cesium.Viewer | null>(null);
  const lines = useRef(new Map<string, Cesium.Entity>());
  const suscLayer = useRef<Cesium.Primitive | Cesium.GroundPrimitive | null>(null);
  const groundOK = useRef(true);
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;
  const [failed, setFailed] = useState<string | null>(null);

  // one-time viewer setup
  useEffect(() => {
    if (!host.current) return;
    const token = import.meta.env.VITE_CESIUM_ION_TOKEN;
    if (token) Cesium.Ion.defaultAccessToken = token;
    const flatOnly = new URLSearchParams(location.search).has("flat");
    const terrain = flatOnly ? undefined : token
      ? Cesium.Terrain.fromWorldTerrain()
      : new Cesium.Terrain(Cesium.ArcGISTiledElevationTerrainProvider.fromUrl(ESRI_ELEVATION));
    let v: Cesium.Viewer;
    try {
      v = new Cesium.Viewer(host.current, {
      animation: false, timeline: false, baseLayerPicker: false, geocoder: false, homeButton: false,
      sceneModePicker: false, navigationHelpButton: false, fullscreenButton: false, infoBox: false,
      selectionIndicator: false,
      baseLayer: Cesium.ImageryLayer.fromProviderAsync(
        Cesium.ArcGisMapServerImageryProvider.fromBasemapType(Cesium.ArcGisBaseMapType.SATELLITE), {}),
      terrain,
      });
    } catch (err) {
      // usually: no WebGL (old GPU driver, locked-down browser). The forecast panel still works.
      setFailed(err instanceof Error ? err.message : String(err));
      return;
    }
    // Weak/software GPUs can't drape lines on terrain: fall back to a flat globe instead of crashing.
    groundOK.current = Cesium.GroundPolylinePrimitive.isSupported(v.scene) && Cesium.GroundPrimitive.isSupported(v.scene);
    const flatten = () => v.scene.setTerrain(new Cesium.Terrain(Promise.resolve(new Cesium.EllipsoidTerrainProvider())));
    if (!groundOK.current) flatten();
    terrain?.errorEvent.addEventListener(flatten);   // terrain server down: keep a usable flat map
    // imagery server down: try OpenStreetMap, then fall back to the plain globe colour
    const esri = v.imageryLayers.get(0);
    onLayerError(esri, () => {
      v.imageryLayers.remove(esri);
      const osm = Cesium.ImageryLayer.fromProviderAsync(
        Promise.resolve(new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" })), {});
      onLayerError(osm, () => v.imageryLayers.remove(osm));
      v.imageryLayers.add(osm);
    });
    v.scene.globe.baseColor = Cesium.Color.fromCssColorString("#2E3B41");
    v.scene.globe.depthTestAgainstTerrain = true;
    v.scene.fog.density = 0.00012;
    v.scene.screenSpaceCameraController.maximumZoomDistance = 600000;
    v.screenSpaceEventHandler.setInputAction((e: { position: Cesium.Cartesian2 }) => {
      const picked = v.scene.pick(e.position);
      const id = picked?.id instanceof Cesium.Entity ? (picked.id.properties?.segment_id?.getValue() as string) : null;
      onSelectRef.current(id ?? null);
    }, Cesium.ScreenSpaceEventType.LEFT_CLICK);
    viewer.current = v;
    (window as unknown as { lrrViewer: Cesium.Viewer }).lrrViewer = v;   // handy in devtools
    return () => { v.destroy(); viewer.current = null; lines.current.clear(); suscLayer.current = null; };
  }, []);

  // draw road segments once, then fly to them
  useEffect(() => {
    const v = viewer.current;
    if (!v || !segments) return;
    v.entities.removeAll();
    lines.current.clear();
    for (const f of segments.features) {
      const e = v.entities.add({
        polyline: {
          positions: Cesium.Cartesian3.fromDegreesArray(f.geometry.coordinates.flat()),
          clampToGround: groundOK.current, width: 5,
          material: new Cesium.ColorMaterialProperty(Cesium.Color.fromCssColorString(LEVEL.low.color)),
        },
        properties: { segment_id: f.properties.segment_id },
      });
      lines.current.set(f.properties.segment_id, e);
    }
    // frame the whole road, looking north-east up the valley towards the high Himalaya
    const pts = segments.features.flatMap((f) => f.geometry.coordinates.map(([x, y]) => Cesium.Cartesian3.fromDegrees(x, y)));
    const sphere = Cesium.BoundingSphere.fromPoints(pts);
    v.camera.flyToBoundingSphere(sphere, {
      offset: new Cesium.HeadingPitchRange(Cesium.Math.toRadians(20), Cesium.Math.toRadians(-42), sphere.radius * 2.1),
      duration: 2.2,
    });
  }, [segments]);

  // recolour on every day / route / selection change
  useEffect(() => {
    lines.current.forEach((e, id) => {
      const lv = levels[id] ?? "low";
      const onRoute = routeIds.size === 0 || routeIds.has(id);
      const base = Cesium.Color.fromCssColorString(LEVEL[lv].color).withAlpha(onRoute ? 1 : 0.35);
      e.polyline!.material = new Cesium.ColorMaterialProperty(id === selected ? Cesium.Color.WHITE : base);
      e.polyline!.width = new Cesium.ConstantProperty(id === selected ? 10 : lv === "low" ? 5 : 7);
    });
  }, [levels, routeIds, selected, segments]);

  // fly to a stretch or segment
  useEffect(() => {
    const v = viewer.current;
    const e = focus && lines.current.get(focus.id);
    if (!v || !e) return;
    const pos = e.polyline!.positions!.getValue(Cesium.JulianDate.now()) as Cesium.Cartesian3[];
    v.camera.flyToBoundingSphere(Cesium.BoundingSphere.fromPoints(pos), {
      offset: new Cesium.HeadingPitchRange(0, Cesium.Math.toRadians(-40), 4500), duration: 1.6,
    });
  }, [focus]);

  // landslide-prone ground: one batched primitive, brown with opacity = susceptibility
  useEffect(() => {
    const v = viewer.current;
    if (!v || !susc) return;
    if (!suscLayer.current) {
      const dLat = susc.cell_m / 111320;
      const instances = susc.cells.filter((c) => c[2] > 0.15).map(([lon, lat, s]) => {
        const dLon = dLat / Math.cos(Cesium.Math.toRadians(lat));
        return new Cesium.GeometryInstance({
          geometry: new Cesium.RectangleGeometry({
            rectangle: Cesium.Rectangle.fromDegrees(lon - dLon / 2, lat - dLat / 2, lon + dLon / 2, lat + dLat / 2),
          }),
          attributes: { color: Cesium.ColorGeometryInstanceAttribute.fromColor(
            Cesium.Color.fromCssColorString("#5B3A1E").withAlpha(Math.min(0.75, 0.15 + s * 0.7))) },
        });
      });
      const opts = { geometryInstances: instances, appearance: new Cesium.PerInstanceColorAppearance({ flat: true, translucent: true }) };
      suscLayer.current = v.scene.primitives.add(groundOK.current ? new Cesium.GroundPrimitive(opts) : new Cesium.Primitive(opts));
    }
    suscLayer.current!.show = showSusc;
  }, [susc, showSusc]);

  return (
    <div ref={host} className="map" role="application" aria-label="3D map of the road, coloured by landslide risk">
      {failed && (
        <p className="map-failed">
          The 3D map needs WebGL, which this browser has turned off. The forecast and route on the left still work.
        </p>
      )}
    </div>
  );
}
