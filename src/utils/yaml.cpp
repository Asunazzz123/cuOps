#include "yaml.h"

#include <stdexcept>

namespace cuops {

Settings::Settings(const std::string& path) : values_(YAML::LoadFile(path)) {
    if (!values_.IsMap()) {
        throw std::runtime_error("expected a YAML mapping in " + path);
    }
}

int Settings::get_int(const std::string& key) const {
    const YAML::Node value = values_[key];
    if (!value.IsDefined()) {
        throw std::runtime_error("missing setting: " + key);
    }
    try {
        return value.as<int>();
    } catch (const YAML::BadConversion&) {
        throw std::runtime_error("expected an integer for " + key);
    }
}

}  // namespace cuops
