#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug 20 14:29:14 2021

@author: Jérémy Bernard, University of Gothenburg
"""

from .GlobalVariables import *
from . import DataUtil
from .DataUtil import safe
import os
import numpy as np


SOURCE_ID_CANDIDATES = ("FID", "OGC_FID", "ID", "OBJECTID", "ID_BUILD", "PK")


def detect_source_id_col(columns, id_field_build=None, exclude_cols=()):
    """Choose the best source feature ID column from loaded building columns.

    If `id_field_build` is explicitly provided, return it. Otherwise pick the
    first case-insensitive match from SOURCE_ID_CANDIDATES that is not in
    `exclude_cols` (e.g. geometry, height, or base-height fields). Returns
    None if no candidate exists (caller falls back to pre-explode feature index).
    """
    if id_field_build is not None and id_field_build != "":
        return id_field_build
    exclude_upper = {c.upper() for c in exclude_cols if c}
    col_by_upper = {
        c.upper(): c for c in columns if c and c.upper() not in exclude_upper
    }
    for cand in SOURCE_ID_CANDIDATES:
        if cand in col_by_upper:
            return col_by_upper[cand]
    return None


def _format_building_desc(source_id, raw_h, raw_b, cx=None, cy=None):
    """Format a user-actionable building description with source ID, centroid,
    height, and raw base."""
    h_val = float(raw_h)
    if raw_b is None:
        b_val = 0.0
    else:
        b_val = float(raw_b)
        if np.isnan(b_val):
            b_val = 0.0
    if cx is not None and cy is not None:
        return (
            f"Building {source_id} "
            f"(centroid=({float(cx):.2f}, {float(cy):.2f}), "
            f"height={h_val:g} m, raw_base={b_val:g} m)"
        )
    return f"Building {source_id} (height={h_val:g} m, raw_base={b_val:g} m)"


def format_grounded_by_rule_msg(details, max_items=50):
    """Format the list of buildings grounded by the clearance rule, capped to
    `max_items` with the total count. Returns None if `details` is empty."""
    if not details:
        return None
    total = len(details)
    shown = details[:max_items]
    items = []
    for d in shown:
        sid = d["source_id"]
        h_val = float(d["height"])
        b_val = float(d["raw_base"])
        cx = d.get("cx")
        cy = d.get("cy")
        if cx is not None and cy is not None:
            items.append(
                f"{sid} (centroid=({float(cx):.2f}, {float(cy):.2f}), "
                f"H={h_val:g} m, raw_base={b_val:g} m)"
            )
        else:
            items.append(f"{sid} (H={h_val:g} m, raw_base={b_val:g} m)")
    if total <= max_items:
        return (
            f"Buildings grounded by clearance rule ({total}): "
            + "; ".join(items)
        )
    return (
        f"Buildings grounded by clearance rule "
        f"(showing first {max_items} of {total}): "
        + "; ".join(items)
        + f"; ... (+{total - max_items} more)"
    )


def validate_and_compute_bases(rows, dz, G=MIN_CLEARANCE_CELLS):
    """Validate raw building rows and compute grounding counts using
    DataUtil.effective_base semantics.

    Parameters
    ----------
    rows : iterable of (source_id, raw_height, raw_base) or
           (source_id, raw_height, raw_base, cx, cy)
        Building rows after filtering HEIGHT_ROO > 0.5.
    dz : float
        Vertical grid resolution (m).
    G : int, default MIN_CLEARANCE_CELLS
        Minimum clearance in vertical cells; raw_base < grounding_threshold_m(dz, G)
        is grounded.

    Returns
    -------
    dict with keys ``n_grounded_by_rule``, ``n_floating``, ``effective_bases``
    (dict mapping source_id -> int effective base),
    ``grounded_by_rule_details`` (list of dicts with source_id, cx, cy,
    height, raw_base), and ``grounding_threshold_m`` (float).

    Raises
    ------
    ValueError
        If any building has base >= height (raw or after rounding), or if a
        floating building has no voxel centre (i - 0.5) * dz in (base, H].
    """
    threshold_m = DataUtil.grounding_threshold_m(dz, G=G)
    n_grounded_by_rule = 0
    n_floating = 0
    effective_bases = {}
    grounded_by_rule_details = []

    for row in rows:
        if len(row) >= 5:
            sid, raw_h, raw_b, cx, cy = row[0], row[1], row[2], row[3], row[4]
        else:
            sid, raw_h, raw_b = row[0], row[1], row[2]
            cx, cy = None, None

        h_val = float(raw_h)
        if raw_b is None:
            b_val = 0.0
        else:
            b_val = float(raw_b)
            if np.isnan(b_val):
                b_val = 0.0

        desc = _format_building_desc(sid, h_val, b_val, cx=cx, cy=cy)

        if b_val > 0.0 and b_val >= h_val:
            raise ValueError(
                f"{desc}: base height ({b_val:g} m) must be strictly less "
                f"than roof height ({h_val:g} m)"
            )

        rounded_h = int(np.floor(h_val + 0.5))
        eff_b = DataUtil.effective_base(b_val, dz, G=G)

        if eff_b > 0:
            if eff_b >= rounded_h:
                raise ValueError(
                    f"{desc}: effective base height ({eff_b:g} m) must be "
                    f"strictly less than rounded roof height ({rounded_h} m)"
                )
            if not DataUtil.has_voxel_centre(eff_b, rounded_h, dz):
                raise ValueError(
                    f"{desc}: no vertical voxel centre (i - 0.5) * dz "
                    f"lies in ({eff_b:g}, {rounded_h}] for dz={dz}"
                )
            n_floating += 1
        elif b_val > 0.0:
            n_grounded_by_rule += 1
            grounded_by_rule_details.append(
                {
                    "source_id": sid,
                    "cx": cx,
                    "cy": cy,
                    "height": h_val,
                    "raw_base": b_val,
                }
            )

        effective_bases[sid] = eff_b

    return {
        "n_grounded_by_rule": n_grounded_by_rule,
        "n_floating": n_floating,
        "effective_bases": effective_bases,
        "grounded_by_rule_details": grounded_by_rule_details,
        "grounding_threshold_m": threshold_m,
    }


def build_base_sql_expr(col_name, dz, G=MIN_CLEARANCE_CELLS):
    """Build the H2GIS SQL CASE expression matching DataUtil.effective_base.

    Delegates to ``DataUtil.build_base_sql_expr`` so Python and SQL share a
    single source of truth.
    """
    return DataUtil.build_base_sql_expr(col_name, dz=dz, G=G)


def build_overlap_check_sql(
    table_name=BUILDING_TABLE_NAME, tol=OVERLAP_AREA_TOLERANCE
):
    """Build H2GIS SQL detecting interior footprint overlaps (> tol m^2)
    between any floating building and any other building (abutting edges OK).
    Returns source feature IDs, overlap area, and centroids/heights/raw bases."""
    return safe("""
        SELECT a.{5}, b.{5},
               ST_AREA(ST_INTERSECTION(a.{1}, b.{1})) AS OVERLAP_AREA,
               ST_X(ST_CENTROID(a.{1})), ST_Y(ST_CENTROID(a.{1})),
               a.{6}, a.{7},
               ST_X(ST_CENTROID(b.{1})), ST_Y(ST_CENTROID(b.{1})),
               b.{6}, b.{7}
        FROM {2} AS a, {2} AS b
        WHERE a.{3} > 0
          AND a.{0} <> b.{0}
          AND (b.{3} = 0 OR a.{0} < b.{0})
          AND a.{1} && b.{1}
          AND ST_INTERSECTS(a.{1}, b.{1})
          AND ST_AREA(ST_INTERSECTION(a.{1}, b.{1})) > {4}
    """).format(
        ID_FIELD_BUILD,
        GEOM_FIELD,
        table_name,
        BLOCK_BASE_FIELD,
        float(tol),
        SOURCE_ID_FIELD,
        HEIGHT_FIELD,
        RAW_BASE_FIELD,
    )


def build_skybridge_precheck_sql(
    mesh_size, table_name=BUILDING_TABLE_NAME
):
    """Build H2GIS SQL for the cheap vector skybridge pre-check:
    a floating building touching or within 1.5*dx of two other footprints whose
    gap is < 2*dx. Returns source feature IDs, gap, and centroids/heights/raw bases."""
    near_dist = 1.5 * float(mesh_size)
    gap_dist = 2.0 * float(mesh_size)
    min_gap = 2.0 * float(GEOMETRY_MERGE_TOLERANCE)
    return safe("""
        SELECT DISTINCT f.{7}, b1.{7}, b2.{7},
               ST_DISTANCE(b1.{1}, b2.{1}) AS GAP,
               ST_X(ST_CENTROID(f.{1})), ST_Y(ST_CENTROID(f.{1})),
               f.{8}, f.{9},
               ST_X(ST_CENTROID(b1.{1})), ST_Y(ST_CENTROID(b1.{1})),
               b1.{8}, b1.{9},
               ST_X(ST_CENTROID(b2.{1})), ST_Y(ST_CENTROID(b2.{1})),
               b2.{8}, b2.{9}
        FROM {2} AS f, {2} AS b1, {2} AS b2
        WHERE f.{3} > 0
          AND b1.{0} <> f.{0}
          AND b2.{0} <> f.{0}
          AND b1.{0} < b2.{0}
          AND f.{1} && ST_EXPAND(b1.{1}, {4})
          AND ST_DWITHIN(f.{1}, b1.{1}, {4})
          AND f.{1} && ST_EXPAND(b2.{1}, {4})
          AND ST_DWITHIN(f.{1}, b2.{1}, {4})
          AND b1.{1} && ST_EXPAND(b2.{1}, {5})
          AND ST_DISTANCE(b1.{1}, b2.{1}) > {6}
          AND ST_DISTANCE(b1.{1}, b2.{1}) < {5}
    """).format(
        ID_FIELD_BUILD,
        GEOM_FIELD,
        table_name,
        BLOCK_BASE_FIELD,
        near_dist,
        gap_dist,
        min_gap,
        SOURCE_ID_FIELD,
        HEIGHT_FIELD,
        RAW_BASE_FIELD,
    )


def loadData(
    fromCad,
    prefix,
    idFieldBuild,
    buildingHeightField,
    vegetationBaseHeight,
    vegetationTopHeight,
    idVegetation,
    vegetationAttenuationFactor,
    cursor,
    buildingFilePath,
    vegetationFilePath,
    srid,
    baseHeightBuild=None,
    dz=DZ,
    meshSize=MESH_SIZE,
    feedback=None,
):
    """Load the input files into the database (could be converted if from CAD)

        Parameters
        _ _ _ _ _ _ _ _ _ _

    fromCad: boolean
        Whether or not the data has to be converted from a CAD file
    prefix: String
        Name of the case to run. Also the name of the subdirectory containing
        the geometry files.
    idFieldBuild: String
        Name of the ID field from the input building data
    buildingHeightField: String
        Name of the height field from the input building data
    vegetationBaseHeight: String
        Name of the base height field from the input vegetation data
    vegetationTopHeight: String
        Name of the top height field from the input vegetation data
    idVegetation: String
        Name of the ID field from the input vegetation data
    vegetationAttenuationFactor: String
        Name of the attenuatiojn factor field from the input vegetation data
    cursor: conn.cursor
        A cursor object, used to perform spatial SQL queries
    buildingFilePath: String
        The path of the file where are saved buildings data
    vegetationFilePath: String
        The path of the file where are saved vegetation data
    srid: int
        The SRID of the data

        Returns
        _ _ _ _ _ _ _ _ _ _

    None"""
    print("Load input data")

    # Create temporary table names (for tables that will be removed at the end
    # of the IProcess)
    buildTablePreSrid = DataUtil.postfix("build_pre_srid")
    vegTablePreSrid = DataUtil.postfix("veg_pre_srid")

    inputDataRel = {}
    inputDataAbs = {}
    # Check if the input comes from CAD file
    if fromCad:
        # IMPORT TRIANGLES AND CONVERT TO BUILDINGS AND VEGETATION GEOMETRIES
        inputDataRel["cadTriangles"] = os.path.join(
            inputDirectory, prefix, inputGeometries["cadTriangles"]
        )
        inputDataAbs["cadTriangles"] = os.path.abspath(
            inputDataRel["cadTriangles"]
        )

        # Load CAD triangles into H2GIS DB
        loadFile(
            cursor=cursor,
            filePath=inputDataAbs["cadTriangles"],
            tableName=CAD_TRIANGLE_NAME,
        )

        if inputGeometries["cadTreesIntersection"]:
            inputDataRel["cadTreesIntersection"] = os.path.join(
                inputDirectory, prefix, inputGeometries["cadTreesIntersection"]
            )
            inputDataAbs["cadTreesIntersection"] = os.path.abspath(
                inputDataRel["cadTreesIntersection"]
            )

            # Load vegetation intersection into H2GIS DB
            loadFile(
                cursor=cursor,
                filePath=inputDataAbs["cadTreesIntersection"],
                tableName=CAD_VEG_INTERSECTION,
            )
            treesZone = CAD_VEG_INTERSECTION
        else:
            cursor.execute(
                safe("""
                DROP TABLE IF EXISTS {0};
                CREATE TABLE {0}(PK INTEGER, {1} GEOMETRY,
                                 {2} DOUBLE, {3} DOUBLE,
                                 {4} INTEGER, {5} DOUBLE)
                """).format(
                    vegTablePreSrid,
                    GEOM_FIELD,
                    VEGETATION_CROWN_BASE_HEIGHT,
                    VEGETATION_CROWN_TOP_HEIGHT,
                    ID_VEGETATION,
                    VEGETATION_ATTENUATION_FACTOR,
                )
            )
            treesZone = None

        # Convert 3D triangles to 2.5 d buildings and tree patches
        fromShp3dTo2_5(
            cursor=cursor,
            triangles3d=CAD_TRIANGLE_NAME,
            TreesZone=treesZone,
            buildTableName=buildTablePreSrid,
            vegTableName=vegTablePreSrid,
            prefix=PREFIX_NAME,
        )

        # Save the building and vegetation layers ready to be used in URock
        DataUtil.saveTable(
            cursor=cursor,
            tableName=buildTablePreSrid,
            filedir=os.path.join(buildingFilePath),
            delete=True,
        )
        DataUtil.saveTable(
            cursor=cursor,
            tableName=vegTablePreSrid,
            filedir=os.path.join(vegetationFilePath),
            delete=True,
        )

    else:
        importQuery = ""
        h2gisBuildSrid = 0
        h2gisVegSrid = 0
        # 1. IMPORT BUILDING GEOMETRIES
        if buildingFilePath:
            # Load buildings into H2GIS DB
            loadFile(
                cursor=cursor,
                filePath=os.path.abspath(buildingFilePath),
                tableName=buildTablePreSrid,
            )

            # Get the building SRID
            cursor.execute(safe("""
                           SELECT ST_SRID({0}) AS SRID FROM {1} LIMIT 1
                           """).format(GEOM_FIELD, buildTablePreSrid))
            h2gisBuildSrid = cursor.fetchall()[0][0]

            # Preserve source feature ID column before touching ID_FIELD_BUILD
            # so validation/overlap/skybridge/grounding messages report user-
            # actionable source IDs rather than post-explode row numbers.
            _track_source_id = baseHeightBuild is not None and baseHeightBuild != ""
            _src_id_col = None
            if _track_source_id:
                _pre_cols = DataUtil.getColumns(cursor, buildTablePreSrid)
                _src_id_col = detect_source_id_col(
                    _pre_cols,
                    id_field_build=idFieldBuild,
                    exclude_cols=(
                        GEOM_FIELD,
                        buildingHeightField,
                        baseHeightBuild,
                    ),
                )
                if _src_id_col is not None and _src_id_col.upper() != SOURCE_ID_FIELD.upper():
                    cursor.execute(
                        safe("""
                        ALTER TABLE {0} DROP COLUMN IF EXISTS {1};
                        ALTER TABLE {0} ADD COLUMN {1} VARCHAR;
                        UPDATE {0} SET {1} = CAST({2} AS VARCHAR);
                        """).format(
                            buildTablePreSrid, SOURCE_ID_FIELD, _src_id_col
                        )
                    )

            # Create an ID FIELD if None.
            if idFieldBuild is None or idFieldBuild == "":
                cursor.execute(safe("""
                   ALTER TABLE {0} DROP COLUMN IF EXISTS {1};
                   ALTER TABLE {0} ADD COLUMN {1} BIGINT AUTO_INCREMENT;
                   """).format(buildTablePreSrid, ID_FIELD_BUILD))
                idFieldBuild = ID_FIELD_BUILD

            if _track_source_id and _src_id_col is None:
                cursor.execute(
                    safe("""
                    ALTER TABLE {0} DROP COLUMN IF EXISTS {1};
                    ALTER TABLE {0} ADD COLUMN {1} VARCHAR;
                    UPDATE {0} SET {1} = CAST({2} AS VARCHAR);
                    """).format(
                        buildTablePreSrid, SOURCE_ID_FIELD, idFieldBuild
                    )
                )

            # Rename building fields to generic names
            if idFieldBuild.upper() != ID_FIELD_BUILD.upper():
                importQuery += """
                    ALTER TABLE {0} DROP COLUMN IF EXISTS {2};
                    ALTER TABLE {0} RENAME COLUMN {1} TO {2};
                    """.format(buildTablePreSrid, idFieldBuild, ID_FIELD_BUILD)
            if buildingHeightField.upper() != HEIGHT_FIELD.upper():
                importQuery += """
                    ALTER TABLE {0} DROP COLUMN IF EXISTS {2};
                    ALTER TABLE {0} RENAME COLUMN {1} TO {2};
                    """.format(
                    buildTablePreSrid, buildingHeightField, HEIGHT_FIELD
                )
            if baseHeightBuild is not None and baseHeightBuild != "":
                if baseHeightBuild.upper() != BLOCK_BASE_FIELD.upper():
                    importQuery += """
                        ALTER TABLE {0} DROP COLUMN IF EXISTS {2};
                        ALTER TABLE {0} RENAME COLUMN {1} TO {2};
                        """.format(
                        buildTablePreSrid, baseHeightBuild, BLOCK_BASE_FIELD
                    )

        else:
            importQuery += """ DROP TABLE IF EXISTS {0};
                               CREATE TABLE {0}({1} INTEGER, {2} GEOMETRY,
                                                {3} INTEGER);
                            """.format(
                buildTablePreSrid, ID_FIELD_BUILD, GEOM_FIELD, HEIGHT_FIELD
            )

        # 2. IMPORT VEGETATION GEOMETRIES
        if vegetationFilePath:
            # Load vegetation into H2GIS DB
            loadFile(
                cursor=cursor,
                filePath=os.path.abspath(vegetationFilePath),
                tableName=vegTablePreSrid,
            )

            # Get the vegetation SRID
            cursor.execute(safe("""
                           SELECT ST_SRID({0}) AS SRID FROM {1} LIMIT 1
                           """).format(GEOM_FIELD, vegTablePreSrid))
            h2gisVegSrid = cursor.fetchall()[0][0]

            # Create an ID FIELD if None.
            if idVegetation is None or idVegetation == "":
                cursor.execute(safe("""
                   ALTER TABLE {0} DROP COLUMN IF EXISTS {1};
                   ALTER TABLE {0} ADD COLUMN {1} BIGINT AUTO_INCREMENT;
                   """).format(vegTablePreSrid, ID_VEGETATION))
                idVegetation = ID_VEGETATION
            # Create an attenuation attribute with default 'DEFAULT_VEG_ATTEN_FACT'
            # if no column
            if (
                vegetationAttenuationFactor is None
                or vegetationAttenuationFactor == ""
            ):
                cursor.execute(
                    safe("""
                   ALTER TABLE {0} DROP COLUMN IF EXISTS {1};
                   ALTER TABLE {0} ADD COLUMN {1} DOUBLE DEFAULT {2};
                   """).format(
                        vegTablePreSrid,
                        VEGETATION_ATTENUATION_FACTOR,
                        DEFAULT_VEG_ATTEN_FACT,
                    )
                )
                vegetationAttenuationFactor = VEGETATION_ATTENUATION_FACTOR
            # Create a base height attribute with default 'DEFAULT_VEG_CROWN_BASE_HEIGHT_FRAC'
            # of the maximum height if no attribute for base height
            if vegetationBaseHeight is None or vegetationBaseHeight == "":
                cursor.execute(
                    safe("""
                   ALTER TABLE {0} DROP COLUMN IF EXISTS {1};
                   ALTER TABLE {0} ADD COLUMN {1} DOUBLE;
                   UPDATE {0} SET {1} = {2} * {3};
                   """).format(
                        vegTablePreSrid,
                        VEGETATION_CROWN_BASE_HEIGHT,
                        DEFAULT_VEG_CROWN_BASE_HEIGHT_FRAC,
                        vegetationTopHeight,
                    )
                )
                vegetationBaseHeight = VEGETATION_CROWN_BASE_HEIGHT

            # Load vegetation data and rename fields to generic names
            if (
                vegetationBaseHeight.upper()
                != VEGETATION_CROWN_BASE_HEIGHT.upper()
            ):
                importQuery += """
                    ALTER TABLE {0} DROP COLUMN IF EXISTS {2};
                    ALTER TABLE {0} RENAME COLUMN {1} TO {2};
                    """.format(
                    vegTablePreSrid,
                    vegetationBaseHeight,
                    VEGETATION_CROWN_BASE_HEIGHT,
                )
            if (
                vegetationTopHeight.upper()
                != VEGETATION_CROWN_TOP_HEIGHT.upper()
            ):
                importQuery += """
                    ALTER TABLE {0} DROP COLUMN IF EXISTS {2};
                    ALTER TABLE {0} RENAME COLUMN {1} TO {2};
                    """.format(
                    vegTablePreSrid,
                    vegetationTopHeight,
                    VEGETATION_CROWN_TOP_HEIGHT,
                )
            if idVegetation.upper() != ID_VEGETATION.upper():
                importQuery += """
                    ALTER TABLE {0} DROP COLUMN IF EXISTS {2};
                    ALTER TABLE {0} RENAME COLUMN {1} TO {2};
                    """.format(vegTablePreSrid, idVegetation, ID_VEGETATION)
            if (
                vegetationAttenuationFactor.upper()
                != VEGETATION_ATTENUATION_FACTOR.upper()
            ):
                importQuery += """
                    ALTER TABLE {0} DROP COLUMN IF EXISTS {2};
                    ALTER TABLE {0} RENAME COLUMN {1} TO {2};
                    """.format(
                    vegTablePreSrid,
                    vegetationAttenuationFactor,
                    VEGETATION_ATTENUATION_FACTOR,
                )
        else:
            importQuery += """ DROP TABLE IF EXISTS {0};
                               CREATE TABLE {0}(PK INTEGER, {1} GEOMETRY,
                                                {2} DOUBLE, {3} DOUBLE,
                                                {4} INTEGER, {5} DOUBLE);
                            """.format(
                vegTablePreSrid,
                GEOM_FIELD,
                VEGETATION_CROWN_BASE_HEIGHT,
                VEGETATION_CROWN_TOP_HEIGHT,
                ID_VEGETATION,
                VEGETATION_ATTENUATION_FACTOR,
            )
        cursor.execute(importQuery)

    # 3. SET VEGETATION AND BUILDING TABLE SRID AND REMOVE SMALL OBSTACLES
    # If H2GIS does not identify any SRID for the tables, set the ones
    # identied by GDAL
    if h2gisBuildSrid == 0 and h2gisVegSrid == 0:
        buildSrid = srid
        vegSrid = srid
    elif h2gisBuildSrid != 0 and h2gisVegSrid == 0:
        buildSrid = h2gisBuildSrid
        vegSrid = h2gisBuildSrid
    elif h2gisBuildSrid == 0 and h2gisVegSrid != 0:
        vegSrid = h2gisVegSrid
        buildSrid = h2gisVegSrid
    else:
        vegSrid = h2gisVegSrid
        buildSrid = h2gisBuildSrid

    has_base_input = (
        (not fromCad)
        and bool(buildingFilePath)
        and (baseHeightBuild is not None and baseHeightBuild != "")
    )
    n_grounded_by_rule = 0
    n_floating = 0
    grounded_by_rule_details = []
    skybridge_warnings = []
    threshold_m = (
        DataUtil.grounding_threshold_m(dz, G=MIN_CLEARANCE_CELLS)
        if has_base_input
        else None
    )

    if has_base_input:
        # Explicitly strip NULL and NaN bases in SQL before validation/rounding
        # rather than relying on H2 NaN comparison semantics.
        cursor.execute(
            safe("""
            UPDATE {0}
            SET {1} = 0
            WHERE {1} IS NULL
               OR LOWER(CAST({1} AS VARCHAR)) = 'nan';
            """).format(buildTablePreSrid, BLOCK_BASE_FIELD)
        )
        cursor.execute(
            safe("""
            SELECT {0}, {1}, {2},
                   ST_X(ST_CENTROID({4})), ST_Y(ST_CENTROID({4}))
            FROM (SELECT {0}, {4},
                         CAST({1} AS DOUBLE) AS {1},
                         CAST({2} AS DOUBLE) AS {2}
                  FROM ST_EXPLODE('{3}'))
            WHERE {1} > 0.5;
            """).format(
                SOURCE_ID_FIELD,
                HEIGHT_FIELD,
                BLOCK_BASE_FIELD,
                buildTablePreSrid,
                GEOM_FIELD,
            )
        )
        raw_rows = cursor.fetchall()
        base_stats = validate_and_compute_bases(
            raw_rows, dz=dz, G=MIN_CLEARANCE_CELLS
        )
        n_grounded_by_rule = base_stats["n_grounded_by_rule"]
        n_floating = base_stats["n_floating"]
        grounded_by_rule_details = base_stats["grounded_by_rule_details"]
        threshold_m = base_stats["grounding_threshold_m"]

    if n_floating == 0:
        # Legacy SQL path verbatim (with default 0 base column)
        cursor.execute(
            safe("""
           DROP TABLE IF EXISTS {0};
           CREATE TABLE {0}
               AS SELECT ST_COLLECTIONEXTRACT(ST_SETSRID({1}, {2}), 3) AS {1},
                         {3}, CAST(ROUND({4}, 0) AS INT) AS {4},
                         0 AS {13}
               FROM     (SELECT  {1}, ROW_NUMBER() OVER (order by {3}) AS {3}, CAST({4} AS DOUBLE) AS {4}
                         FROM ST_EXPLODE('{5}'))
               WHERE {4} > 0.5;
           DROP TABLE IF EXISTS {6};
           CREATE TABLE {6}
               AS SELECT ST_COLLECTIONEXTRACT(ST_SETSRID({1}, {12}), 3) AS {1},
                         ROW_NUMBER() OVER (ORDER by {7}) AS {7}, {8}, {9}, {10}
               FROM ST_EXPLODE('{11}')
               WHERE {9} > 0.5;
           """).format(
                BUILDING_TABLE_NAME,
                GEOM_FIELD,
                buildSrid,
                ID_FIELD_BUILD,
                HEIGHT_FIELD,
                buildTablePreSrid,
                VEGETATION_TABLE_NAME,
                ID_VEGETATION,
                VEGETATION_CROWN_BASE_HEIGHT,
                VEGETATION_CROWN_TOP_HEIGHT,
                VEGETATION_ATTENUATION_FACTOR,
                vegTablePreSrid,
                vegSrid,
                BLOCK_BASE_FIELD,
            )
        )
    else:
        base_sql_expr = build_base_sql_expr(
            BLOCK_BASE_FIELD, dz=dz, G=MIN_CLEARANCE_CELLS
        )
        cursor.execute(
            safe("""
           DROP TABLE IF EXISTS {0};
           CREATE TABLE {0}
               AS SELECT ST_COLLECTIONEXTRACT(ST_SETSRID({1}, {2}), 3) AS {1},
                         {3}, {15}, CAST(ROUND({4}, 0) AS INT) AS {4},
                         {14} AS {13},
                         {13} AS {16}
               FROM     (SELECT  {1}, ROW_NUMBER() OVER (order by {3}) AS {3},
                                 {15},
                                 CAST({4} AS DOUBLE) AS {4},
                                 CAST({13} AS DOUBLE) AS {13}
                         FROM ST_EXPLODE('{5}'))
               WHERE {4} > 0.5;
           DROP TABLE IF EXISTS {6};
           CREATE TABLE {6}
               AS SELECT ST_COLLECTIONEXTRACT(ST_SETSRID({1}, {12}), 3) AS {1},
                         ROW_NUMBER() OVER (ORDER by {7}) AS {7}, {8}, {9}, {10}
               FROM ST_EXPLODE('{11}')
               WHERE {9} > 0.5;
           """).format(
                BUILDING_TABLE_NAME,
                GEOM_FIELD,
                buildSrid,
                ID_FIELD_BUILD,
                HEIGHT_FIELD,
                buildTablePreSrid,
                VEGETATION_TABLE_NAME,
                ID_VEGETATION,
                VEGETATION_CROWN_BASE_HEIGHT,
                VEGETATION_CROWN_TOP_HEIGHT,
                VEGETATION_ATTENUATION_FACTOR,
                vegTablePreSrid,
                vegSrid,
                BLOCK_BASE_FIELD,
                base_sql_expr,
                SOURCE_ID_FIELD,
                RAW_BASE_FIELD,
            )
        )

        # Index building table for overlap and skybridge checks
        cursor.execute(
            safe("{0};{1};").format(
                DataUtil.createIndex(
                    tableName=BUILDING_TABLE_NAME,
                    fieldName=GEOM_FIELD,
                    isSpatial=True,
                ),
                DataUtil.createIndex(
                    tableName=BUILDING_TABLE_NAME,
                    fieldName=BLOCK_BASE_FIELD,
                    isSpatial=False,
                ),
            )
        )

        # Hard error on interior overlap (> OVERLAP_AREA_TOLERANCE m^2)
        # between any floating building and any other building (abutting edges OK)
        cursor.execute(
            build_overlap_check_sql(
                table_name=BUILDING_TABLE_NAME, tol=OVERLAP_AREA_TOLERANCE
            )
        )
        overlaps = cursor.fetchall()
        if overlaps:
            pairs_str = "; ".join(
                f"[{_format_building_desc(r[0], r[5], r[6], cx=r[3], cy=r[4])} "
                f"<-> {_format_building_desc(r[1], r[9], r[10], cx=r[7], cy=r[8])}, "
                f"area={float(r[2]):.3f} m^2]"
                for r in overlaps
            )
            raise ValueError(
                f"Floating building footprint overlaps another building "
                f"(interior area > {OVERLAP_AREA_TOLERANCE} m^2): {pairs_str}"
            )

        # Cheap vector pre-check warning for possible skybridge over a 1-cell alley
        cursor.execute(
            build_skybridge_precheck_sql(
                mesh_size=meshSize, table_name=BUILDING_TABLE_NAME
            )
        )
        skybridge_rows = cursor.fetchall()
        for row in skybridge_rows:
            f_desc = _format_building_desc(
                row[0], row[6], row[7], cx=row[4], cy=row[5]
            )
            b1_desc = _format_building_desc(
                row[1], row[10], row[11], cx=row[8], cy=row[9]
            )
            b2_desc = _format_building_desc(
                row[2], row[14], row[15], cx=row[12], cy=row[13]
            )
            msg = (
                f"WARNING: {f_desc} is a possible skybridge over "
                f"a 1-cell alley between {b1_desc} and {b2_desc} "
                f"(gap {float(row[3]):.2f} m < {2.0 * float(meshSize):.2f} m)"
            )
            skybridge_warnings.append(msg)
            print(msg)
            if feedback:
                feedback.pushWarning(msg)

    if has_base_input:
        summary_msg = (
            f"Building base height field '{baseHeightBuild}': "
            f"grounding threshold: base < {MIN_CLEARANCE_CELLS} x vertical resolution "
            f"(= {threshold_m:g} m at dz={dz} m); "
            f"{n_floating} floating, {n_grounded_by_rule} grounded by "
            f"clearance rule"
        )
        print(summary_msg)
        if feedback:
            feedback.setProgressText(summary_msg)
        grounded_list_msg = format_grounded_by_rule_msg(
            grounded_by_rule_details, max_items=50
        )
        if grounded_list_msg:
            print(grounded_list_msg)
            if feedback:
                feedback.setProgressText(grounded_list_msg)

    if not DEBUG:
        # Drop intermediate tables
        cursor.execute(
            "DROP TABLE IF EXISTS {0}".format(
                ",".join([vegTablePreSrid, buildTablePreSrid])
            )
        )

    return {
        "baseHeightBuild": baseHeightBuild if has_base_input else None,
        "n_grounded_by_rule": n_grounded_by_rule,
        "n_floating": n_floating,
        "skybridge_warnings": skybridge_warnings,
        "grounding_threshold_m": threshold_m,
        "dz": dz,
        "G": MIN_CLEARANCE_CELLS,
        "grounded_by_rule_details": grounded_by_rule_details,
    }


def loadFile(cursor, filePath, tableName, srid=None, srid_repro=None):
    """Load a file in the database according to its extension

        Parameters
        _ _ _ _ _ _ _ _ _ _

    cursor: conn.cursor
        A cursor object, used to perform spatial SQL queries
    filePath: String
        Path of the file to load
    tableName: String
        Name of the table for the loaded file
    srid: int, default None
        SRID of the loaded file (if known)
    srid_repro: int, default None
        SRID if you want to reproject the data

        Returns
        _ _ _ _ _ _ _ _ _ _

    None"""
    print("Load table '{0}'".format(tableName))

    # Get the input building file extension and the appropriate h2gis read
    # function name
    fileExtension = filePath.split(".")[-1]
    readFunction = DataUtil.readFunction(fileExtension)

    if readFunction == "CSVREAD":
        cursor.execute(safe("""
           DROP TABLE IF EXISTS {0};
           CREATE TABLE {0}
               AS SELECT * FROM {2}('{1}');
            """).format(tableName, filePath, readFunction))
    else:  # Import and then copy into a new table to remove all constraints (primary keys...)
        cursor.execute(safe("""
           DROP TABLE IF EXISTS TEMPO, {0};
            CALL {2}('{1}','TEMPO');
            CREATE TABLE {0}
                AS SELECT *
                FROM TEMPO;
            """).format(tableName, filePath, readFunction))

    if srid_repro:
        reproject_function = "ST_TRANSFORM("
        reproject_srid = ", {0})".format(srid_repro)
    else:
        reproject_function = ""
        reproject_srid = ""

    if srid:
        listCols = DataUtil.getColumns(cursor, tableName)
        listCols.remove(GEOM_FIELD)
        listCols_sql = ",".join(listCols)
        if listCols_sql != "":
            listCols_sql += ","

        cursor.execute(
            safe("""
           DROP TABLE IF EXISTS TEMPO_LOAD;
           CREATE TABLE TEMPO_LOAD
               AS SELECT {0} {4}ST_SETSRID({1}, {2}){5} AS {1}
               FROM {3};
           DROP TABLE {3};
           ALTER TABLE TEMPO_LOAD RENAME TO {3}
           """).format(
                listCols_sql,
                GEOM_FIELD,
                srid,
                tableName,
                reproject_function,
                reproject_srid,
            )
        )


def fromShp3dTo2_5(
    cursor,
    triangles3d,
    TreesZone,
    buildTableName,
    vegTableName,
    prefix=PREFIX_NAME,
    save=True,
):
    """Convert 3D shapefile to 2.5 D shapefiles distinguishing
    buildings from trees if the surface intersecting trees is passed

                Parameters
                _ _ _ _ _ _ _ _ _ _

            cursor: conn.cursor
                A cursor object, used to perform spatial SQL queries
            triangles3d: String
                Name of the table containing the 3D geometries from the CAD
            TreesZone: String
                Name of the table containing the zones intersecting trees triangles
            buildTableName: String
                Name of the output building table name
            vegTableName: String
                Name of the output vegetation table name
            prefix: String, default PREFIX_NAME
                Prefix to add to the output table name
            save: boolean, default True
                Whether or not the resulting 2.5 layers are saved

                Returns
                _ _ _ _ _ _ _ _ _ _

            None"""
    print("From 3D to 2.5D geometries")

    # Create temporary table names (for tables that will be removed at the end
    # of the IProcess)
    trianglesWithId = DataUtil.postfix("triangles_with_id")
    trees2d = DataUtil.postfix("trees_2d")
    buildings2d = DataUtil.postfix("buildings_2d")
    treesCovered = DataUtil.postfix("trees_covered")
    buildingsCovered = DataUtil.postfix("buildings_covered")

    # Add ID to the input data and remove vertical polygons...
    cursor.execute(safe("""
       DROP TABLE IF EXISTS {0};
       CREATE TABLE {0}(ID BIGINT AUTO_INCREMENT, {1} GEOMETRY)
            AS (SELECT CAST((row_number() over()) as Integer) AS ID, {1}
                FROM ST_EXPLODE('(SELECT * FROM {2} WHERE ST_AREA({1})>0)'))
            """).format(trianglesWithId, GEOM_FIELD, triangles3d))

    if TreesZone:
        # Identify triangles being trees and convert them to 2D polygons
        cursor.execute(
            safe("""
           {6};
           {7};
           DROP TABLE IF EXISTS {0};
           CREATE TABLE {0}
                AS SELECT   a.ID, ST_FORCE2D(a.{1}) AS {1},
                            CAST(ST_ZMAX(a.{1}) AS INT) AS {2},
                            CAST(ST_ZMIN(a.{1}) AS INT) AS {3}
                FROM    {4} AS a, {5} AS b
                WHERE   a.{1} && b.{1} AND ST_INTERSECTS(a.{1}, b.{1})
                """).format(
                trees2d,
                GEOM_FIELD,
                VEGETATION_CROWN_TOP_HEIGHT,
                VEGETATION_CROWN_BASE_HEIGHT,
                trianglesWithId,
                TreesZone,
                DataUtil.createIndex(
                    tableName=trianglesWithId,
                    fieldName=GEOM_FIELD,
                    isSpatial=True,
                ),
                DataUtil.createIndex(
                    tableName=TreesZone, fieldName=GEOM_FIELD, isSpatial=True
                ),
            )
        )

        # Identify triangles being buildings and convert them to 2D polygons
        cursor.execute(
            safe("""
            {5};
            {6};
            DROP TABLE IF EXISTS {0};
            CREATE TABLE {0}
                AS SELECT   a.ID, ST_FORCE2D(a.{1}) AS {1},
                            CAST(ST_ZMAX(a.{1}) AS INT) AS {2}
                FROM    {3} AS a LEFT JOIN {4} AS b
                ON      a.ID = b.ID
                WHERE   b.ID IS NULL
                """).format(
                buildings2d,
                GEOM_FIELD,
                HEIGHT_FIELD,
                trianglesWithId,
                trees2d,
                DataUtil.createIndex(
                    tableName=trianglesWithId, fieldName="ID", isSpatial=False
                ),
                DataUtil.createIndex(
                    tableName=trees2d, fieldName="ID", isSpatial=False
                ),
            )
        )

        # Identify unique trees triangles keeping only the highest one whenever
        # 2 triangles are superimposed
        cursor.execute(
            safe("""
            {9};
            {10};
            {11};
            DROP TABLE IF EXISTS {0};
            CREATE TABLE {0}
                AS SELECT   b.ID AS ID
                FROM    {3} AS a, {3} AS b
                WHERE   a.{1} && b.{1} AND
                        (ST_COVERS(a.{1}, b.{1}) AND a.{2} > b.{2} OR
                        ST_EQUALS(a.{1}, b.{1}) AND a.{2} = b.{2} AND a.ID < b.ID)
                GROUP BY b.ID;
           CREATE INDEX IF NOT EXISTS id_ID_{0} ON {0}(ID);
           DROP TABLE IF EXISTS {4};
           CREATE TABLE {4}
               AS SELECT    a.ID AS {5}, a.{1}, a.{2}, 0 AS {6}, {7} AS {8}
               FROM         {3} AS a LEFT JOIN {0} AS b
                            ON a.ID = b.ID
           WHERE    b.ID IS NULL
            """).format(
                treesCovered,
                GEOM_FIELD,
                VEGETATION_CROWN_TOP_HEIGHT,
                trees2d,
                vegTableName,
                ID_VEGETATION,
                VEGETATION_CROWN_BASE_HEIGHT,
                DEFAULT_VEG_ATTEN_FACT,
                VEGETATION_ATTENUATION_FACTOR,
                DataUtil.createIndex(
                    tableName=trees2d, fieldName=GEOM_FIELD, isSpatial=True
                ),
                DataUtil.createIndex(
                    tableName=trees2d,
                    fieldName=VEGETATION_CROWN_TOP_HEIGHT,
                    isSpatial=False,
                ),
                DataUtil.createIndex(
                    tableName=trees2d, fieldName="ID", isSpatial=False
                ),
            )
        )

    else:
        # Convert building triangles to to 2.5D polygons
        cursor.execute(
            safe("""
           DROP TABLE IF EXISTS {0};
           CREATE TABLE {0}
                AS SELECT   ID, ST_FORCE2D({1}) AS {1},
                            CAST(ST_ZMAX({1}) AS INT) AS {2}
                FROM    {3}
                """).format(
                buildings2d, GEOM_FIELD, HEIGHT_FIELD, trianglesWithId
            )
        )

    # Identify unique building triangles keeping only the highest one whenever
    # 2 triangles are superimposed
    cursor.execute(
        safe("""
        {6};
        {7};
        {8};
        DROP TABLE IF EXISTS {0};
        CREATE TABLE {0}
            AS SELECT   b.ID AS ID
            FROM    {3} AS a, {3} AS b
            WHERE   a.{1} && b.{1} AND
                    (ST_COVERS(a.{1}, b.{1}) AND a.{2} > b.{2} OR
                    ST_EQUALS(a.{1}, b.{1}) AND a.{2} = b.{2} AND a.ID < b.ID)
            GROUP BY b.ID;
        {9};
        DROP TABLE IF EXISTS {4};
        CREATE TABLE {4}
            AS SELECT    a.ID AS {5}, a.{1}, a.{2}
            FROM         {3} AS a LEFT JOIN {0} AS b
                         ON a.ID = b.ID
        WHERE    b.ID IS NULL
            """).format(
            buildingsCovered,
            GEOM_FIELD,
            HEIGHT_FIELD,
            buildings2d,
            buildTableName,
            ID_FIELD_BUILD,
            DataUtil.createIndex(
                tableName=buildings2d, fieldName="ID", isSpatial=False
            ),
            DataUtil.createIndex(
                tableName=buildings2d, fieldName=GEOM_FIELD, isSpatial=True
            ),
            DataUtil.createIndex(
                tableName=buildings2d, fieldName=HEIGHT_FIELD, isSpatial=False
            ),
            DataUtil.createIndex(
                tableName=buildingsCovered, fieldName="ID", isSpatial=False
            ),
        )
    )

    if not DEBUG:
        # Drop intermediate tables
        cursor.execute(
            safe("DROP TABLE IF EXISTS {0}").format(
                ",".join([trianglesWithId, trees2d, buildings2d])
            )
        )
