from builtins import str
import os

# This file prints out run information used for each specific run
from time import strftime

from .GlobalVariables import *
from . import DataUtil


def writeRunInfo(
    folderPath,
    build_file,
    heightBuild,
    veg_file,
    attenuationVeg,
    baseHeightVeg,
    topHeightVeg,
    z_ref,
    v_ref,
    windDirection,
    profileType,
    profileFile,
    meshSize,
    dz,
    baseHeightBuild=None,
    nGroundedByRule=None,
    nFloating=None,
):

    # with open(folderPath + '/RunInfoSOLWEIG.txt', 'w') as file:           	#FO#
    # FO#
    with open(folderPath + "/RunInfoURock.txt", "w") as file:
        file.write(
            "This file provides run settings for the URock run initiated at: "
            + strftime("%a, %d %b %Y %H:%M:%S")
        )
        file.write("\n")
        file.write("\n")
        file.write("Version: " + "URock v2023a")
        file.write("\n")
        file.write("\n")
        file.write("SURFACE DATA")
        file.write("\n")
        if build_file is not None:
            file.write("Building layer: " + build_file)
            file.write("\n")
            file.write("Building height (attribute name): " + heightBuild)
            file.write("\n")
            if baseHeightBuild:
                threshold_m = DataUtil.grounding_threshold_m(
                    dz, G=MIN_CLEARANCE_CELLS
                )
                file.write(
                    "Building base height (attribute name): "
                    + str(baseHeightBuild)
                )
                file.write("\n")
                file.write(
                    f"Grounding threshold: base < {MIN_CLEARANCE_CELLS} x vertical resolution "
                    f"(= {threshold_m:g} m at dz={dz} m)"
                )
            else:
                file.write(
                    "Building base height (attribute name): None (default 0)"
                )
            file.write("\n")
            if nGroundedByRule is not None:
                file.write(
                    "Buildings grounded by clearance rule: "
                    + str(nGroundedByRule)
                )
                file.write("\n")
            if nFloating is not None:
                file.write("Floating buildings: " + str(nFloating))
                file.write("\n")
        else:
            file.write("No building data used")
            file.write("\n")

        if veg_file is not None:
            file.write("Vegetation layer: " + veg_file)
            file.write("\n")
            file.write(
                "Vegetation top height (attribute name): " + topHeightVeg
            )
            file.write("\n")
            if baseHeightVeg is not None:
                file.write(
                    "Vegetation base height (attribute name): " + baseHeightVeg
                )
            else:
                file.write(
                    "Vegetation base height (fraction of top height): "
                    + str(DEFAULT_VEG_CROWN_BASE_HEIGHT_FRAC)
                )
            file.write("\n")
            if attenuationVeg is not None:
                file.write(
                    "Attenuation though vegetation (attribute name): "
                    + attenuationVeg
                )
            else:
                file.write(
                    "Attenuation though vegetation (value): "
                    + str(DEFAULT_VEG_ATTEN_FACT)
                )
            file.write("\n")

        else:
            file.write("No vegetation data used")
            file.write("\n")

        file.write("METEOROLOGICAL DATA")
        file.write("\n")

        if profileFile is not None:
            file.write("Wind profile file: " + profileFile)
            file.write("\n")

        else:
            file.write("Reference height for wind (m): " + str(z_ref))
            file.write("\n")
            file.write(
                "Reference wind speed at ref height (m/s): " + str(v_ref)
            )
            file.write("\n")
            file.write("Wind direction (° from North): " + str(windDirection))
            file.write("\n")
            file.write("Wind profile type: " + profileType)
            file.write("\n")

        file.write("\n")
        file.write("MODEL SETTINGS")
        file.write("\n")

        file.write("Horizontal resolution (m): " + str(meshSize))
        file.write("\n")
        file.write("Vertical resolution (m): " + str(dz))
        file.write("\n")

        file.write("\n")
        file.close()


def appendBaseHeightStats(
    folderPath,
    baseHeightBuild=None,
    nGroundedByRule=0,
    nFloating=0,
    dz=None,
    G=MIN_CLEARANCE_CELLS,
    groundedByRuleDetails=None,
):
    """Append building base-height grounding/floating counts to RunInfoURock.txt
    if that metadata file already exists in folderPath."""
    if not folderPath:
        return
    run_info_path = os.path.join(folderPath, "RunInfoURock.txt")
    if not os.path.exists(run_info_path):
        return
    with open(run_info_path, "a") as file:
        file.write("BUILDING BASE HEIGHT SUMMARY\n")
        file.write(
            "Building base height (attribute name): "
            + (str(baseHeightBuild) if baseHeightBuild else "None (default 0)")
            + "\n"
        )
        if baseHeightBuild and dz is not None:
            threshold_m = DataUtil.grounding_threshold_m(dz, G=G)
            file.write(
                f"Grounding threshold: base < {G} x vertical resolution "
                f"(= {threshold_m:g} m at dz={dz} m)\n"
            )
        file.write(
            "Buildings grounded by clearance rule: "
            + str(nGroundedByRule)
            + "\n"
        )
        if groundedByRuleDetails:
            from . import loadData

            grounded_msg = loadData.format_grounded_by_rule_msg(
                groundedByRuleDetails, max_items=50
            )
            if grounded_msg:
                file.write(grounded_msg + "\n")
        file.write("Floating buildings: " + str(nFloating) + "\n")
        file.write("\n")


def formatLaneWarning(
    nLaneCells,
    windDirection,
    nParallel=None,
    nPerp=None,
):
    """Format the 1-cell lateral-gap warning message, splitting parallel-to-wind
    (not mass-consistent) and perpendicular-to-wind (dead-end slots, benign)
    counts when provided."""
    if nParallel is not None and nPerp is not None:
        return (
            f"{int(nLaneCells)} fluid cells are in 1-cell gaps for wind "
            f"direction {windDirection}: {int(nParallel)} parallel to wind "
            f"(velocities not mass-consistent, known upstream solver limit), "
            f"{int(nPerp)} perpendicular to wind (dead-end slots, benign)"
        )
    return (
        f"{int(nLaneCells)} fluid cells are in 1-cell gaps for wind "
        f"direction {windDirection}; velocities there are not "
        f"mass-consistent (known upstream solver limit)"
    )


def appendLaneWarning(
    folderPath,
    nLaneCells,
    windDirection,
    message=None,
    nParallel=None,
    nPerp=None,
):
    """Append a 1-cell lateral-gap solver warning to RunInfoURock.txt
    if that metadata file already exists in folderPath. Never blocks."""
    if not folderPath or not nLaneCells or nLaneCells <= 0:
        return
    run_info_path = os.path.join(folderPath, "RunInfoURock.txt")
    if not os.path.exists(run_info_path):
        return
    if message is None:
        message = formatLaneWarning(
            nLaneCells=nLaneCells,
            windDirection=windDirection,
            nParallel=nParallel,
            nPerp=nPerp,
        )
    with open(run_info_path, "a") as file:
        file.write("WARNING: " + message + "\n")
        # if metfileexist == 1:
        #     file.write('Meteorological file: ' + filePath_metfile)
        #     file.write('\n')
        #     if onlyglobal == 1:
        #         file.write('Diffuse and direct shortwave radiation estimated from global radiation')
        #         file.write('\n')
        # else:
        #     file.write('Meteorological file not used')
        #     file.write('\n')							#FO# ' ' -> file.write('\n')
        #     file.write('Year: ' + str(metdata[0, 0]))
        #     file.write('\n')
        #     file.write('Day of Year: ' + str(metdata[0, 1]))
        #     file.write('\n')
        #     file.write('Hour: ' + str(metdata[0, 2]))
        #     file.write('\n')
        #     file.write('Minute: ' + str(metdata[0, 3]))
        #     file.write('\n')
        #     file.write('Air temperature: ' + str(metdata[0, 11]))	#FO# Ait -> Air
        #     file.write('\n')
        #     file.write('Relative humidity: ' + str(metdata[0, 10]))
        #     file.write('\n')
        #     file.write('Global radiation: ' + str(metdata[0, 14]))
        #     file.write('\n')
        #     file.write('Diffuse radiation: ' + str(metdata[0, 21]))
        #     file.write('\n')
        #     file.write('Direct radiation: ' + str(metdata[0, 22]))
        #     file.write('\n')

        # file.write('\n')
        # file.write('ENVIRONMENTAL PARAMETERS')
        # file.write('\n')
        # file.write('Albedo of walls: ' + str(albedo_b))
        # file.write('\n')
        # file.write('Albedo of ground (not used if land cover scheme is active): ' + str(albedo_g))
        # file.write('\n')
        # file.write('Emissivity (walls): ' + str(ewall))
        # file.write('\n')
        # file.write('Emissivity of ground (not used if land cover scheme is active): ' + str(eground))
        # file.write('\n')
        # file.write('\n')
        # file.write('ADDITIONAL SETTINGS')
        # file.write('\n')
        # if elvis == 1:
        #     file.write('Sky emissivity adjusted according to Jonsson et al. (2005)')
        #     file.write('\n')
        # if cyl == 1:
        #     file.write('Human considered as a standing cylinder')	#FO# '' -> standing
        # else:
        #     file.write('Human considered as a standing cube')
        # file.write('\n')
        # if ani == 1:
        #     file.write('Anisotropic sky diffuse shortwave (Perez et al. 1993) and longwave (Martin & Berdahl, 1984) radiation')
        # else:
        #     file.write('Isotropic sky')
        # file.write('\n')
        # file.close()
