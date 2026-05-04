#pragma once

#include <fstream>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <vector>

using json = nlohmann::json;

namespace clat {

struct Message {
  std::size_t count;
  MPI_Datatype type;
  void *data = nullptr;
};
} // namespace clat

class Config {
private:
  MPI_Datatype MapDataType(const std::string &key) {
    if (key == "char")
      return MPI_CHAR;
    if (key == "int")
      return MPI_INT;
    if (key == "short")
      return MPI_SHORT;
    if (key == "long")
      return MPI_LONG;
    if (key == "long long")
      return MPI_LONG_LONG;
    if (key == "unsigned char")
      return MPI_UNSIGNED_CHAR;
    if (key == "unsigned short")
      return MPI_UNSIGNED_SHORT;
    if (key == "unsigned int")
      return MPI_UNSIGNED;
    if (key == "unsigned long")
      return MPI_UNSIGNED_LONG;
    if (key == "float")
      return MPI_FLOAT;
    if (key == "double")
      return MPI_DOUBLE;
    if (key == "long double")
      return MPI_LONG_DOUBLE;
    if (key == "bool")
      return MPI_CXX_BOOL;
    if (key == "int8_t")
      return MPI_INT8_T;
    if (key == "int16_t")
      return MPI_INT16_T;
    if (key == "int32_t")
      return MPI_INT32_T;
    if (key == "int64_t")
      return MPI_INT64_T;
    if (key == "uint8_t")
      return MPI_UINT8_T;
    if (key == "uint16_t")
      return MPI_UINT16_T;
    if (key == "uint32_t")
      return MPI_UINT32_T;
    if (key == "uint64_t")
      return MPI_UINT64_T;
    if (key == "byte")
      return MPI_BYTE;
    if (key == "packed")
      return MPI_PACKED;
    if (key == "complex float")
      return MPI_CXX_FLOAT_COMPLEX;
    if (key == "complex double")
      return MPI_CXX_DOUBLE_COMPLEX;

    return MPI_DATATYPE_NULL;
  }

public:
  int iterations;
  bool useCustomType = false;

  clat::Message msg;

  Config(std::string &filename) {

    std::ifstream f(filename);
    json data = json::parse(f);

    iterations = data.value("iterations", 100);

    if (data["message"]["type"].is_array()) {
      useCustomType = true;

      std::vector<int> block_lengths;
      std::vector<MPI_Datatype> block_types;
      std::vector<MPI_Aint> block_displacements;

      for (auto &element : data["message"]) {
        block_lengths.push_back(element.value("blocklength",1));
        block_types.push_back(MapDataType(element["type"]));
        block_displacements.push_back(static_cast<MPI_Aint>(element["displacement"]));
      }
      MPI_Type_create_struct(
          block_lengths.size(),
          block_lengths.data(),
          block_displacements.data(), 
          block_types.data(),
          &msg.type
      );

      MPI_Type_commit(&msg.type); 

    } else {
      msg.type = MapDataType(data["message"]["type"]);
    }

    MPI_Aint lb, extent;
    MPI_Type_get_extent(msg.type, &lb, &extent);
    std::size_t num_elements = data["message"].value("count", 1);

    msg.count = num_elements;
    msg.data = std::malloc(extent * num_elements);
  }

  ~Config() {
    if(msg.data){
      std::free(msg.data);
      msg.data = nullptr;
    }

    if(useCustomType) MPI_Type_free(&msg.type);
  }
};
