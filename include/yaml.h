#pragma once

#include <string>
#include <yaml-cpp/yaml.h>

namespace cuops {

class Settings {
public:
    explicit Settings(const std::string& path);
    int get_int(const std::string& key) const;

private:
    YAML::Node values_;
};

}  // namespace cuops

