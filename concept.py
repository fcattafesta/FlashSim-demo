import os
import tempfile
import argparse
import ROOT
import numpy as np

from cpp_code import (
    generate_scalar_buffer,
    generate_vector_buffer,
    generate_scalar_extractor,
    generate_vector_extractor,
    generate_writer,
)


EFFICIENCY_THRESHOLD = 0.5
np.random.seed(123)


def oversample(input_tree, oversampling=1, start=0, stop=-1):
    tmp_file = ROOT.TFile(tempfile.mkstemp(suffix=".root", dir=".")[1], "RECREATE")
    if oversampling > 1:
        module_path = os.path.join(os.path.dirname(__file__), "oversample.h")
        ROOT.gInterpreter.ProcessLine(f'#include "{module_path}"')
        input_tree = ROOT.oversample(input_tree, tmp_file, oversampling, start, stop)
    return input_tree, tmp_file


def extract(extractor, rdf, obj_type, size, input_columns):
    # Extract input data from RDF to numpy buffer
    print(f"Extracting {obj_type} data with extractor: {extractor.__class__.__name__}")
    buffer = np.zeros(size, dtype=np.float32)
    extractor.set_buffer(buffer)
    extractor.reset()
    if obj_type == "vector":
        _lengths = np.zeros(int(rdf.Count().GetValue()), dtype=np.int32)
        print(f"Setting lengths for vector extraction: {_lengths}")
        extractor.set_lengths(_lengths)
    rdf.Foreach(extractor, ["rdfentry_"] + input_columns)  # Filling
    return rdf, buffer


def efficiency(buffer):
    # Object selection (only for vector collections)
    prob = np.random.uniform(size=buffer.shape[0])
    return buffer[prob > EFFICIENCY_THRESHOLD]


def inference(buffer, output_buffer):
    # Mock torch based inference
    print("ML inference")
    for i in range(output_buffer.shape[1]):
        if i < buffer.shape[1]:
            output_buffer[:, i] = buffer[:, i] * np.random.standard_normal(size=buffer.shape[0])
        else:
            output_buffer[:, i] = np.random.uniform(-3, 3, size=buffer.shape[0])
    return output_buffer


def muons_from_gen(rdf, output_columns):
    print("Module: muons_from_gen")
    simulated_columns = ["from_gen_Muon_pt", "from_gen_Muon_eta", "from_gen_Muon_phi"]
    # Input preprocessing
    rdf = (
        rdf.Define("GenMuon_mask", "abs(GenPart_pdgId) == 13")
        .Define("GenMuon_pt", "GenPart_pt[GenMuon_mask]")
        .Define("GenMuon_eta", "GenPart_eta[GenMuon_mask]")
        .Define("nGenMuon", "GenMuon_pt.size()")
    )
    length = int(rdf.Sum("nGenMuon").GetValue())
    print(f"Number of muons from gen: {length}")
    input_columns = ["GenMuon_pt", "GenMuon_eta"]
    input_columns_types = [rdf.GetColumnType(col) for col in input_columns]
    # Create extractor
    extractor = generate_vector_extractor(len(input_columns), input_columns_types, "muons_from_gen")
    # Get the buffer
    rdf, buffer = extract(extractor, rdf, "vector", (length, len(input_columns)), input_columns)
    len_before = len(buffer)
    print("Extracted data:\n", buffer)
    # Efficiency (it modifies the lenght of the collection)
    buffer = efficiency(buffer)
    print("After efficiency:\n", buffer)
    print(f"Lenght {len_before} -> {len(buffer)}")
    # Object Simulation
    simulated = np.zeros((len(buffer), len(simulated_columns)), dtype=np.float32)
    simulated = inference(buffer, simulated)
    print("Simulated data:\n", simulated)
    # Write the inference result on the output buffer
    output_buffer = generate_vector_buffer("muons_from_gen", len(simulated_columns))
    output_buffer.set_buffer(simulated.astype(np.float32))
    # This is needed when batching to get the right event index from the buffer
    offsets = np.array([0, len(simulated)], dtype=np.long)
    output_buffer.set_offsets(offsets)
    # Define the output columns on the RDF
    rdf = (
        rdf.Define("from_gen_Muon_pt", "FlashSim::buffermuons_from_gen.get<ROOT::VecOps::RVec<float>>(rdfentry_, 0)")
        .Define("from_gen_Muon_eta", "FlashSim::buffermuons_from_gen.get<ROOT::VecOps::RVec<float>>(rdfentry_, 1)")
        .Define("from_gen_Muon_phi", "FlashSim::buffermuons_from_gen.get<ROOT::VecOps::RVec<float>>(rdfentry_, 2)")
    )
    output_columns.extend(simulated_columns)
    return rdf, output_columns, output_buffer


def muons_from_jet(rdf, output_columns):
    print("Module: muons_from_jet")
    simulated_columns = ["from_jet_Muon_pt", "from_jet_Muon_eta", "from_jet_Muon_phi"]
    length = int(rdf.Sum("nJet").GetValue())
    print(f"Number of muons from jet: {length}")
    input_columns = ["Jet_pt", "Jet_eta"]
    input_columns_types = [rdf.GetColumnType(col) for col in input_columns]
    extractor = generate_vector_extractor(len(input_columns), input_columns_types, "muons_from_jet")
    rdf, buffer = extract(extractor, rdf, "vector", (length, len(input_columns)), input_columns)
    len_before = len(buffer)
    print("Extracted data:\n", buffer)
    buffer = efficiency(buffer)
    print("After efficiency:\n", buffer)
    print(f"Lenght {len_before} -> {len(buffer)}")
    simulated = np.zeros((len(buffer), len(simulated_columns)), dtype=np.float32)
    simulated = inference(buffer, simulated)
    print("Simulated data:\n", simulated)
    output_buffer = generate_vector_buffer("muons_from_jet", len(simulated_columns))
    output_buffer.set_buffer(simulated.astype(np.float32))
    offsets = np.array([0, len(simulated)], dtype=np.long)
    output_buffer.set_offsets(offsets)
    rdf = (
        rdf.Define("from_jet_Muon_pt", "FlashSim::buffermuons_from_jet.get<ROOT::VecOps::RVec<float>>(rdfentry_, 0)")
        .Define("from_jet_Muon_eta", "FlashSim::buffermuons_from_jet.get<ROOT::VecOps::RVec<float>>(rdfentry_, 1)")
        .Define("from_jet_Muon_phi", "FlashSim::buffermuons_from_jet.get<ROOT::VecOps::RVec<float>>(rdfentry_, 2)")
    )
    output_columns.extend(simulated_columns)
    return rdf, output_columns, output_buffer


def muons_post(rdf, output_columns):
    # Post-processor module:
    #   * Define (or Redefine) new variables (not produced by the inference)
    #   * Type casting
    #   * Merge and Match the simulated collections

    rdf = (
        rdf.Define("Muon_pt", "ROOT::VecOps::Concatenate(from_gen_Muon_pt, from_jet_Muon_pt)")
        .Define("Muon_eta", "ROOT::VecOps::Concatenate(from_gen_Muon_eta, from_jet_Muon_eta)")
        .Define("Muon_phi", "ROOT::VecOps::Concatenate(from_gen_Muon_phi, from_jet_Muon_phi)")
        .Define("nMuon", "(int)(from_gen_Muon_pt.size() + from_jet_Muon_pt.size())")
    )
    output_columns.remove("from_gen_Muon_pt")
    output_columns.remove("from_gen_Muon_eta")
    output_columns.remove("from_gen_Muon_phi")
    output_columns.remove("from_jet_Muon_pt")
    output_columns.remove("from_jet_Muon_eta")
    output_columns.remove("from_jet_Muon_phi")
    output_columns.extend(["Muon_pt", "Muon_eta", "Muon_phi", "nMuon"])
    return rdf, output_columns


def met(rdf, output_columns):
    # As a scalar, no efficiency is needed (always reconstructed).
    # Therefore the buffer/event index alignment is always right (no offsets needed in output)
    print("Module: met")
    simulated_columns = ["MET_pt", "MET_phi"]
    length = int(rdf.Count().GetValue())
    print(f"Number of events for MET: {length}")
    input_columns = ["Pileup_nTrueInt"]
    input_columns_types = [rdf.GetColumnType(col) for col in input_columns]
    extractor = generate_scalar_extractor(len(input_columns), input_columns_types, "met")
    rdf, buffer = extract(extractor, rdf, "scalar", length, input_columns)
    buffer = buffer.reshape(-1, 1)
    simulated = np.zeros((length, len(simulated_columns)), dtype=np.float32)
    simulated = inference(buffer, simulated)
    print("Simulated MET data:\n", simulated)
    output_buffer = generate_scalar_buffer("met", len(simulated_columns))
    output_buffer.set_buffer(simulated.astype(np.float32))
    rdf = rdf.Define("MET_pt", "FlashSim::buffermet.get<float>(rdfentry_, 0)").Define(
        "MET_phi", "FlashSim::buffermet.get<float>(rdfentry_, 1)"
    )
    output_columns.extend(simulated_columns)
    return rdf, output_columns, output_buffer


def flashsim(rdf):
    # FlashSim is just a sequence of modules
    output_columns = []
    rdf, output_columns, _ = muons_from_gen(rdf, output_columns)
    rdf, output_columns, _ = muons_from_jet(rdf, output_columns)
    rdf, output_columns = muons_post(rdf, output_columns)
    rdf, output_columns, _ = met(rdf, output_columns)
    return rdf, output_columns


def simulate(input_path, output_path, oversampling):
    # Ideal `simulate`: input (e.g. NANOAODSIM, or NANOGEN) to Snapshot
    input_file = ROOT.TFile.Open(input_path)
    events_tree = input_file.Get("Events")
    # In this case we copy the input x <oversampling> times
    events_tree, tmp_file = oversample(events_tree, oversampling)
    rdf = ROOT.RDataFrame(events_tree)
    rdf, output_columns = flashsim(rdf)
    print("Output columns: ", output_columns)
    if oversampling > 1:
        output_columns.extend(["fold", "progressive"])
    rdf.Snapshot("Events", output_path, output_columns)
    print(f"Output written to {output_path}")
    # Copy other TTrees (e.g. Runs, etc.)
    # ...
    if os.path.exists(tmp_file.GetName()):
        tmp_file.Close()
        os.remove(tmp_file.GetName())


def simulate_current_version(input_path, output_path, oversampling):
    # Current implementation of `simulate`
    # input -> custom writer
    input_file = ROOT.TFile.Open(input_path)
    events_tree = input_file.Get("Events")
    events_tree, tmp_file = oversample(events_tree, oversampling)
    output_file = ROOT.TFile(output_path, "RECREATE")
    output_tree = ROOT.TTree("Events", "Events")
    rdf = ROOT.RDataFrame(events_tree)
    rdf, output_columns = flashsim(rdf)
    print("Output columns: ", output_columns)
    if oversampling > 1:
        output_columns.extend(["fold", "progressive"])
    cols = [(col, rdf.GetColumnType(col)) for col in output_columns]
    writer = generate_writer("output", cols)
    writer.set_tree(output_tree)
    rdf.Foreach(writer, output_columns)
    print(f"Output written to {output_path}")
    # Copy other TTrees
    # ...
    output_file.cd()
    output_tree.Write()
    output_file.Close()
    input_file.Close()
    if os.path.exists(tmp_file.GetName()):
        tmp_file.Close()
        os.remove(tmp_file.GetName())


def create_test_file():
    filepath = "test.root"
    if os.path.exists(filepath):
        return filepath
    rdf = (
        ROOT.RDataFrame(1)
        .Define(
            "GenPart_pt",
            "ROOT::VecOps::RVec<float>({92.22, 89.97, 76.23, 70.13, 69.40, 64.80, 54.64, 29.17, 25.52, 21.88})",
        )
        .Define(
            "GenPart_eta",
            "ROOT::VecOps::RVec<float>({-2.13, -0.85, -0.83, -0.17, -0.02, 0.37, 0.67, 0.92, 1.89, 2.36})",
        )
        .Define(
            "GenPart_pdgId",
            "ROOT::VecOps::RVec<int>({-15, 13, -13, 15, 14, -13, 15, -13, 11, 11})",
        )
        .Define("Jet_pt", "ROOT::VecOps::RVec<float>({71.76, 62.41, 46.04, 44.21, 40.98, 39.04, 35.60})")
        .Define("Jet_eta", "ROOT::VecOps::RVec<float>({0.02, 0.25, -0.55, 0.18, 2.17, -2.36, 1.05})")
        .Define("nJet", "Jet_pt.size()")
        .Define("nGenPart", "GenPart_pt.size()")
        .Define("Pileup_nTrueInt", "(float)20")
        .Define("event", "(ULong64_t)0")
    )
    rdf.Snapshot("Events", filepath)
    return filepath


def get_args():
    parser = argparse.ArgumentParser(description="FlashSim prototype")
    parser.add_argument("--output_path", type=str, default="output.root")
    parser.add_argument("--oversampling", type=int, default=1)
    parser.add_argument("--simulate_version", type=str, choices=["current", "new"], default="new")
    return parser.parse_args()


def main():
    args = get_args()
    output_path = args.output_path
    oversampling = args.oversampling
    input_path = create_test_file()
    if args.simulate_version == "current":
        simulate_current_version(input_path, output_path, oversampling)
    else:
        simulate(input_path, output_path, oversampling)


if __name__ == "__main__":
    main()
