// Minimal local project operations using VC3D's own native libraries.
// The caller creates disposable projects only. No sockets, user profiles or plugins.
#include <vc/core/types/ProjectCreation.hpp>
#include <vc/core/types/VolumePkg.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace vc::project;

float coord(const std::string& text) {
    std::size_t end = 0;
    const float val = std::stof(text, &end);
    if (end != text.size() || !std::isfinite(val) || val < 0 || val > 16777215)
        throw std::invalid_argument("Invalid coordinate");
    return val;
}

int main(int argc, char** argv) try {
    if (argc < 3) throw std::invalid_argument("Expected operation and disposable project path");
    const std::string op(argv[1]);
    const fs::path path = fs::absolute(argv[2]);
    if (path.filename() != "inkbatch.vcproj" || fs::is_symlink(path))
        throw std::invalid_argument("Expected a dedicated inkbatch.vcproj");
    if (op == "create" && argc >= 5) {
        const auto store = path.parent_path() / "inkbatch.vcobj";
        if (fs::exists(path) || fs::exists(store)) throw std::runtime_error("Use an empty output folder");
        for (int i = 3; i < argc; ++i) {
            if (!fs::is_regular_file(fs::path(argv[i]) / "0" / ".zarray"))
                throw std::invalid_argument("Only local Zarr volumes are supported");
        }
        vc::objects::OpenOptions options;
        options.author = "InkBatch";
        createProject(path, "InkBatch", {StoreChoice::Mode::New, store}, options,
                      fs::canonical(argv[3]).string());
        auto pkg = VolumePkg::open(path, {});
        auto ids = pkg->volumeIDs();
        if (ids.size() != 1) throw std::runtime_error("Missing base volume");
        pkg->setCurrentVolumeId(ids.front());
        for (int i = 4; i < argc; ++i) {
            if (!pkg->addVolumeEntry(fs::canonical(argv[i]).string()))
                throw std::runtime_error("Duplicate overlay");
        }
        pkg.reset();
        // VC3D defaults to absolute paths for sibling volumes. Make this trial movable.
        auto doc = ProjectDocument::load(path);
        auto data = doc.data();
        for (auto& volume : data.at("volumes")) {
            auto p = doc.resolve(volume.at("location").get<std::string>());
            volume["location"] = fs::relative(p, path.parent_path()).generic_string();
        }
        doc.replace(std::move(data));
    } else if (op == "select" && argc == 9) {
        // The same VolumePkg setter called by VC3D's BBox control.
        auto pkg = VolumePkg::open(path, {});
        Rect3D box;
        for (int i = 0; i < 3; ++i) {
            box.low[i] = coord(argv[3+i]);
            box.high[i] = coord(argv[6+i]);
            if (box.low[i] > box.high[i]) throw std::invalid_argument("Inverted box");
        }
        pkg->setFocusBounds(box, true);
    } else if (op != "inspect" || argc != 3) {
        throw std::invalid_argument("Expected create, select or inspect");
    }
    // Reopen so the check includes serialization, resolution and overlay compatibility.
    auto pkg = VolumePkg::open(path, {});
    const auto active = pkg->currentVolumeId();
    if (active.empty() || !pkg->volume(active)) throw std::runtime_error("Unresolved primary volume");
    const auto ids = pkg->volumeIDs();
    for (const auto& id : ids) {
        if (!pkg->volume(id) || !pkg->overlayCompatible(active, id))
            throw std::runtime_error("Incompatible layer " + id);
    }
    json reply{{"active", active}, {"ids", ids}, {"enabled", pkg->focusBoundsEnabled()}};
    if (auto b = pkg->focusBounds()) {
        reply["low"] = {b->low[0],b->low[1],b->low[2]};
        reply["high"] = {b->high[0],b->high[1],b->high[2]};
    }
    std::cout << "INKBATCH " << reply.dump() << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
