# -*- coding: utf-8 -*-
import zipfile
import os
import shutil
import errno
import numpy as np
import sys
from pathlib import Path
import platform
from packaging import version
from datetime import datetime
from .GlobalVariables import *
import re


def decompressZip(
    dirPath, inputFileName, outputFileBaseName=None, deleteZip=False
):
    """
    Decompress zip file.

    Parameters
    _ _ _ _ _ _ _ _ _ _
        dirPath: String
            Directory path where is located the zip file
        inputFileName: String
            Name of the file to unzip (with .zip at the end)
        outputFileBaseName: String
            Base name of the file to unzip (without extension)
        deleteZip: boolean, default False
            Whether or not the input zip file should be removed

    Returns
    -------
        None
    """
    print("Start decompressing zip file")

    with open(os.path.join(dirPath, inputFileName), "rb") as zipsrc:
        zfile = zipfile.ZipFile(zipsrc)
        for member in zfile.infolist():
            print(member.filename + " is being decompressed")
            if outputFileBaseName is None:
                target_path = os.path.join(dirPath, member.filename)
            else:
                # Initialize output file path
                target_path = os.path.join(dirPath, outputFileBaseName)
                extension = "." + member.filename.split(".")[-1]
                target_path += extension

            # Create a folder if needed
            if target_path.endswith("/"):  # folder entry, create
                try:
                    os.makedirs(target_path)
                except (OSError, IOError) as err:
                    # Windows may complain if the folders already exist
                    if err.errno != errno.EEXIST:
                        raise
                continue
            with open(target_path, "wb") as outfile, zfile.open(
                member
            ) as infile:
                shutil.copyfileobj(infile, outfile)

    return None


def degToRad(angleDeg, origin=0, direction="CLOCKWISE"):
    """Convert angle arrays from degrees to radian.

    Parameters
        _ _ _ _ _ _ _ _ _ _
                angleDeg : float
                        Angle in degrees
                origin : float, default 0
                        Origin of the input degree coordinates (given in a reference North clockwise coordinate system)
                direction : {"CLOCKWISE", "COUNTER-CLOCKWISE"}, default "CLOCKWISE"
                        Direction where go the input coordinate

    Returns
        _ _ _ _ _ _ _ _ _ _
                angle in radian (trigonometric reference).
    """
    if direction == "CLOCKWISE":
        d = 1
    if direction == "COUNTER-CLOCKWISE":
        d = -1

    return (angleDeg + d * origin) * np.pi / 180


def postfix(tableName, suffix=None, separator="_"):
    """Add a suffix to an input table name

    Parameters
        _ _ _ _ _ _ _ _ _ _
                tableName : String
                        Name of the input table
        suffix : String, default None (then current datetime is used as string)
            Suffix to add to the table name
        separator : String, default "_"
            Character to separate tableName from suffix


    Returns
        _ _ _ _ _ _ _ _ _ _
                The input table name with the suffix"""
    if suffix is None:
        suffix = datetime.now().strftime("%Y%m%d%H%M%S")

    return tableName + separator + suffix


def prefix(tableName, prefix=PREFIX_NAME, separator="_"):
    """Add a suffix to an input table name

    Parameters
        _ _ _ _ _ _ _ _ _ _
                tableName : String
                        Name of the input table
        prefix : String
            Prefix to add to the table name
        separator : String, default "_"
            Character to separate prefix from tableName

    Returns
        _ _ _ _ _ _ _ _ _ _
                The input table name with the prefix"""
    if prefix == "":
        return tableName
    else:
        return prefix + separator + tableName


def getColumns(cursor, tableName):
    """Get the column name of a table into a list

    Parameters
        _ _ _ _ _ _ _ _ _ _
        cursor: conn.cursor
            A cursor object, used to perform spatial SQL queries
                tableName : String
                        Name of the input table

    Returns
        _ _ _ _ _ _ _ _ _ _
                columnNames: list
            A list of the table column names"""
    cursor.execute(safe("""SELECT * FROM {0}""").format(tableName))
    columnNames = [info[0] for info in cursor.description]

    return columnNames


def readFunction(extension):
    """Return the name of the right H2GIS function to use depending of the file extension

    Parameters
        _ _ _ _ _ _ _ _ _ _
        extension: String
            Extension of the vector file (shp or geojson)

    Returns
        _ _ _ _ _ _ _ _ _ _
                h2gisFunctionName: String
            Return the name of the H2GIS function to use"""
    if extension.lower() == "shp":
        return "SHPREAD"
    elif extension.lower() == "geojson":
        return "GEOJSONREAD"
    elif extension.lower() == "csv":
        return "CSVREAD"
    elif extension.lower() == "fgb":
        return "FGBREAD"


def createIndex(tableName, fieldName, isSpatial):
    """Return the SQL query needed to create an index on a given field of a
    given table. The index should be indicated as spatial if the field is
    a geometry field.

    Parameters
        _ _ _ _ _ _ _ _ _ _
        tableName: String
            Name of the table
        fieldName: String
            Name of the field the index will be created on
        isSpatial: boolean
            Whether or not the index is a spatial index (should be True if
                                                         the field is a geometry field)

    Returns
        _ _ _ _ _ _ _ _ _ _
                query: String
            Return the SQL query needed to create the index"""
    spatialKeyWord = ""
    if isSpatial:
        spatialKeyWord = " SPATIAL "
    if isinstance(fieldName, type([])):
        query = f"""CREATE {spatialKeyWord} INDEX IF NOT EXISTS id_{"_".join(fieldName)}_{tableName}
                ON {tableName}({",".join(fieldName)});"""
    else:
        query = f"""CREATE {spatialKeyWord} INDEX IF NOT EXISTS id_{fieldName}_{tableName}
                ON {tableName}({fieldName});"""
    return query


def radToDeg(data, origin=90, direction="CLOCKWISE"):
    """Convert angle arrays from radian to degree.

    Parameters
        _ _ _ _ _ _ _ _ _ _
                data : pd.Series()
                        Array containing the angle values to convert from radian to degree.
                origin : float
                        Origin of the output coordinate (given in a reference trigonometric coordinate)
                direction : {"CLOCKWISE", "COUNTER-CLOCKWISE"}, default "CLOCKWISE"
                        Direction where go the output coordinate

    Returns
        _ _ _ _ _ _ _ _ _ _
                Array containing the data in degree coordinate.
    """
    if direction == "CLOCKWISE":
        degree = (360 - data * 180 / np.pi) + origin
    if direction == "COUNTER-CLOCKWISE":
        degree = (data * 180 / np.pi) - origin

    degree[degree > 360] = degree[degree > 360] - 360
    degree[degree < 0] = degree[degree < 0] + 360

    return degree


def windDirectionFromXY(windSpeedEast, windSpeedNorth):
    """
    Calculates wind direction from wind speeds in carthesian coordinates.

    Parameters
    _ _ _ _ _ _ _ _ _ _
        windSpeedEast: pd.Series
            Wind speed along a West->East axis (m/s)
        windSpeedNorth: pd.Series
            Wind speed along a South->North axis (m/s)

    Returns
    -------
        pd.Series containing the wind direction from East counterclockwise.
    """
    # Calculate the angle in Radian in a [-pi/2, pi/2]
    radAngle = np.zeros(windSpeedEast.shape)
    radAngle[windSpeedEast == 0] = 0
    if isinstance(windSpeedEast, type(pd.Series())):
        radAngle[windSpeedEast != 0] = np.arctan(
            windSpeedNorth[windSpeedEast != 0].divide(
                windSpeedEast[windSpeedEast != 0]
            )
        )
    else:
        radAngle[windSpeedEast != 0] = np.arctan(
            windSpeedNorth[windSpeedEast != 0]
            / windSpeedEast[windSpeedEast != 0]
        )

    # Add or subtract pi.2 for left side trigonometric circle vectors
    radAngle[(windSpeedEast <= 0) & (windSpeedNorth > 0)] = (
        radAngle[(windSpeedEast <= 0) & (windSpeedNorth > 0)] + np.pi
    )
    radAngle[(windSpeedEast < 0) & (windSpeedNorth <= 0)] = (
        radAngle[(windSpeedEast < 0) & (windSpeedNorth <= 0)] + np.pi
    )
    radAngle[(windSpeedEast >= 0) & (windSpeedNorth < 0)] = (
        radAngle[(windSpeedEast >= 0) & (windSpeedNorth < 0)] + 2 * np.pi
    )

    return radAngle


def getExtremumPoint(
    pointsTable, axis, extremum, secondAxisExtremum, cursor, prefix_name
):
    """Identify the point geometry being an extremum ("MIN" or "MAX"") of a polygon
    along a given axis ("X" or "Y"). If two points are at the same "X" (or "Y"),
    keep only lowest value or highest ("MIN" or "MAX") along the second
    axis "Y" (or "X").

    Parameters
        _ _ _ _ _ _ _ _ _ _
        pointsTable: String
            Name of the table containing the points corresponding to all polygons,
            the polygon id and the extremum of the polygon we are looking for
        axis: string
            Axis along which the extremum is spotted.
                -> "X": along x-axis
                -> "Y": along y-axis
        extremum: string
            Type of extremum to spot:
                -> "MIN": minimum value
                -> "MAX": maximum value
        secondAxisExtremum: string
            If two points fit with the extremum value, keep only one value depending
            on the value along the second axis.
                -> "MIN": keep the point corresponding to the lowest value
                along the other axis
                -> "MAX": keep the point corresponding to the highest value
                along the other axis
                -> "AVG": keep an average value of the points being along the
                other axis
        cursor: conn.cursor
            A cursor object, used to perform spatial SQL queries
        prefix: String, default PREFIX_NAME
            Prefix to add to the output table name

    Returns
        _ _ _ _ _ _ _ _ _ _
                extremumPointTable: String
            Return the table containing the expected extremum point for each polygon
    """
    # Output base name
    outputBaseName = safe("{0}_{1}_{2}_POINTS").format(
        pointsTable, axis, extremum
    )

    # Name of the output table
    extremumPointTable = prefix(outputBaseName, prefix=prefix_name)

    # Extremum field name
    extremumField = axis + "_" + extremum

    # Set the secondary axis and the point creation query depending on 1st axis
    if axis == "X":
        secondaryAxis = "Y"
        pointCreationQuery = safe("ST_POINT({0}, {1}({2}))").format(
            axis, secondAxisExtremum, secondaryAxis
        )
    else:
        secondaryAxis = "X"
        pointCreationQuery = safe("ST_POINT({1}({2}), {0})").format(
            axis, secondAxisExtremum, secondaryAxis
        )

    # Identify the extremum point
    cursor.execute(
        safe("""
           {0}{1}{2}
           DROP TABLE IF EXISTS {3};
           CREATE TABLE {3}({4} INTEGER, {5} GEOMETRY)
               AS SELECT {4}, {6}
               FROM {7}
               WHERE {8} = {9}
               GROUP BY {4};
           """).format(
            createIndex(
                tableName=pointsTable,
                fieldName=ID_FIELD_STACKED_BLOCK,
                isSpatial=False,
            ),
            createIndex(
                tableName=pointsTable, fieldName=axis, isSpatial=False
            ),
            createIndex(
                tableName=pointsTable, fieldName=extremumField, isSpatial=False
            ),
            extremumPointTable,
            ID_FIELD_STACKED_BLOCK,
            GEOM_FIELD,
            pointCreationQuery,
            pointsTable,
            axis,
            extremumField,
        )
    )

    return extremumPointTable


# SHOULD BE DELETED SINCE ALREADY IN UMEP !!!


def locate_py():
    # get Python version
    str_ver_qgis = sys.version.split(" ")[0]

    try:
        # non-Linux
        path_py = os.environ["PYTHONHOME"]
    except Exception:
        # Linux
        path_py = sys.executable

    # convert to Path for eaiser processing
    path_py = Path(path_py)

    # pre-defined paths for python executable
    dict_pybin = {
        "Darwin": path_py / "bin" / "python3",
        "Windows": path_py
        / (
            "../../bin/pythonw.exe"
            if version.parse(str_ver_qgis) >= version.parse("3.9.1")
            else "pythonw.exe"
        ),
        "Linux": path_py,
    }

    # python executable
    path_pybin = dict_pybin[platform.system()]

    if path_pybin.exists():
        return path_pybin
    else:
        raise RuntimeError(
            "UMEP cannot locate the Python interpreter used by QGIS!"
        )


def validate_sql_inputs(
    idLines=None,
    idPolygons=None,
    srid_lines=None,
    srid_polygons=None,
    urock_srid=None,
    lines_file=None,
    polygons_file=None,
):
    """
    Validate inputs to prevent SQL injection.
    """
    # Validate field names: must be valid SQL identifiers (alphanumeric +
    # underscore, start with letter or underscore)
    identifier_pattern = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

    if idLines and not identifier_pattern.match(idLines):
        raise ValueError(f"Invalid idLines field name: {idLines}")
    if idPolygons and not identifier_pattern.match(idPolygons):
        raise ValueError(f"Invalid idPolygons field name: {idPolygons}")

    # Validate SRIDs: must be integers
    def validate_srid(srid, name):
        if srid is not None:
            try:
                int(srid)
            except (ValueError, TypeError):
                raise ValueError(f"Invalid {name}: {srid} (must be integer)")

    validate_srid(srid_lines, "srid_lines")
    validate_srid(srid_polygons, "srid_polygons")
    validate_srid(urock_srid, "urock_srid")

    # Validate file paths: ensure no single quotes (basic check)
    def validate_file_path(file_path, name):
        if file_path and "'" in file_path:
            raise ValueError(
                f"Invalid {name}: {file_path} (contains single quotes)"
            )

    validate_file_path(lines_file, "lines_file")
    validate_file_path(polygons_file, "polygons_file")


def safe(s):
    """
    Dummy function to mark a string as safe for SQL queries. This is used to
    bypass the SQL injection check for specific queries that are already validated.
    """
    return s


def grounding_threshold_m(dz, G=MIN_CLEARANCE_CELLS):
    """Return the grounding threshold in metres: float(G) * float(dz).

    Grounding rule (in grid cells): a building is grounded (base := 0) iff its
    raw base height satisfies ``raw_base < G x vertical resolution``
    (``= G * dz`` m at vertical resolution ``dz``). Single source of truth for
    threshold semantics.
    """
    return float(G) * float(dz)


def effective_base(raw_base, dz, G=MIN_CLEARANCE_CELLS):
    """Compute the effective base height (m) for a building.

    Grounding and snapping rule:
    - None / NaN -> 0 (grounded).
    - Grounded iff ``raw_base < G x vertical resolution``
      (``grounding_threshold_m(dz, G)``), tested on the RAW value before
      rounding. Returns 0 when grounded.
    - Otherwise floating:
      - When ``dz < 1``: snap half-up to multiples of ``dz``
        (``floor(raw / dz + 0.5) * dz``); if that falls below the threshold
        ``G * dz``, use the smallest multiple of ``dz`` >= threshold.
      - When ``dz >= 1``: round half-up to integer metres
        (``floor(raw + 0.5)``), matching building heights; if rounding would
        drop below ``G * dz``, round up to ``ceil(raw)``.
    """
    if raw_base is None:
        return 0
    val = float(raw_base)
    if np.isnan(val):
        return 0
    d = float(dz)
    threshold = grounding_threshold_m(d, G=G)
    if val < threshold:
        return 0
    if d < 1.0:
        eps = 1e-12
        n_steps = int(np.floor(val / d + 0.5))
        snapped = n_steps * d
        if snapped < threshold - eps:
            n_min = int(np.ceil((threshold - eps) / d))
            snapped = n_min * d
        return float(snapped)
    rounded = int(np.floor(val + 0.5))
    if rounded < threshold:
        rounded = int(np.ceil(val))
    return rounded


def build_base_sql_expr(col_name, dz, G=MIN_CLEARANCE_CELLS):
    """Build the H2GIS SQL CASE expression mirroring ``effective_base``.

    Explicitly treats NULL and NaN as grounded (0) using
    ``LOWER(CAST(col AS VARCHAR)) = 'nan'`` instead of relying on H2's NaN
    equality semantics (H2 evaluates NaN = NaN as TRUE).
    - When ``dz < 1``: snaps floating bases half-up to multiples of ``dz`` as
      ``DOUBLE`` (clamped to the smallest multiple of ``dz >= G * dz``).
    - When ``dz >= 1``: rounds floating bases half-up to integer metres
      (``INT``), matching building heights.
    """
    d = float(dz)
    threshold = grounding_threshold_m(d, G=G)
    null_or_nan = (
        f"{col_name} IS NULL OR LOWER(CAST({col_name} AS VARCHAR)) = 'nan'"
    )
    if d < 1.0:
        eps = 1e-12
        n_min = int(np.ceil((threshold - eps) / d))
        min_multiple = float(n_min * d)
        d_sql = f"CAST({d!r} AS DOUBLE)"
        snapped_sql = f"(FLOOR({col_name} / {d_sql} + 0.5) * {d_sql})"
        return (
            f"CASE "
            f"WHEN {null_or_nan} OR {col_name} < {threshold!r} THEN CAST(0.0 AS DOUBLE) "
            f"WHEN {snapped_sql} < ({threshold!r} - 1e-12) THEN CAST({min_multiple!r} AS DOUBLE) "
            f"ELSE CAST({snapped_sql} AS DOUBLE) "
            f"END"
        )
    return (
        f"CASE "
        f"WHEN {null_or_nan} OR {col_name} < {threshold} THEN 0 "
        f"WHEN CAST(FLOOR({col_name} + 0.5) AS INT) < {threshold} THEN CAST(CEIL({col_name}) AS INT) "
        f"ELSE CAST(FLOOR({col_name} + 0.5) AS INT) "
        f"END"
    )


def n_air_voxels(base, dz):
    """Return the number of air voxels below a building with base height `base`
    on a vertical grid with spacing `dz`: floor(base / dz + 0.5 + eps)."""
    return int(np.floor(float(base) / float(dz) + 0.5 + 1e-12))


def has_voxel_centre(base, height, dz):
    """Return True iff at least one vertical voxel centre (i - 0.5) * dz
    (for integer i >= 1) lies in the half-open solid interval (base, height]."""
    b = float(base)
    h = float(height)
    d = float(dz)
    if np.isnan(b) or np.isnan(h) or d <= 0 or h <= b:
        return False
    i_min = max(1, int(np.floor(b / d + 0.5 + 1e-12)) + 1)
    while (i_min - 0.5) * d <= b + 1e-12:
        i_min += 1
    z_min = (i_min - 0.5) * d
    return z_min <= h + 1e-12


def lane_mask_by_axis(solid):
    """Identify fluid cells in 1-cell lateral gaps split by wind-relative axis.

    In URock's rotated solver grid (shape (nx, ny, nz)), wind blows along the
    y-axis (axis 1, North -> South) and x (axis 0) is cross-wind:
    - ``parallel``: fluid cells whose two x-neighbours (i-1, i+1) are both
      solid (1-cell alleys parallel to the wind; velocities are not
      mass-consistent due to the upstream lateral solver limit).
    - ``perpendicular``: fluid cells whose two y-neighbours (j-1, j+1) are both
      solid (1-cell dead-end slots perpendicular to the wind; benign).

    Parameters
    ----------
    solid : numpy.ndarray (3D, bool-like)
        Solid voxel mask of shape (nx, ny, nz).

    Returns
    -------
    parallel : numpy.ndarray (3D, bool)
        Fluid cells in 1-cell gaps parallel to the wind (bounded in x).
    perpendicular : numpy.ndarray (3D, bool)
        Fluid cells in 1-cell gaps perpendicular to the wind (bounded in y).
    """
    s = np.asarray(solid, dtype=bool)
    fluid = ~s
    parallel = np.zeros_like(s)
    perpendicular = np.zeros_like(s)
    parallel[1:-1, :, :] = s[:-2, :, :] & s[2:, :, :] & fluid[1:-1, :, :]
    perpendicular[:, 1:-1, :] = s[:, :-2, :] & s[:, 2:, :] & fluid[:, 1:-1, :]
    return parallel, perpendicular


def lane_mask(solid, dilate=True):
    """Identify fluid cells in 1-cell lateral gaps and (optionally) their 3x3x3 dilation.

    Marks every fluid cell (~solid) whose two lateral neighbours in x are both
    solid, or whose two lateral neighbours in y are both solid. When
    ``dilate=True`` (default), also dilates that mask by 1 cell in all three
    axes (3x3x3 neighbourhood); when ``dilate=False``, skips the dilation and
    returns ``(mask, None)``.

    Parameters
    ----------
    solid : numpy.ndarray (3D, bool-like)
        Solid voxel mask of shape (nx, ny, nz).
    dilate : bool, default True
        Whether to compute and return the 3x3x3 dilation.

    Returns
    -------
    mask : numpy.ndarray (3D, bool)
        Un-dilated 1-cell lateral-lane fluid mask.
    dilated : numpy.ndarray (3D, bool) or None
        3x3x3 dilation of `mask` if `dilate=True`, else None.
    """
    parallel, perpendicular = lane_mask_by_axis(solid)
    m = parallel | perpendicular
    if not dilate:
        return m, None
    d = m.copy()
    for ax in range(3):
        e = d.copy()
        sl = [slice(None)] * 3
        a_ = list(sl)
        b_ = list(sl)
        a_[ax] = slice(1, None)
        b_[ax] = slice(None, -1)
        e[tuple(a_)] |= d[tuple(b_)]
        e[tuple(b_)] |= d[tuple(a_)]
        d = e
    return m, d
