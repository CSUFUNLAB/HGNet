#include "ns3/command-line.h"
#include "ns3/config.h"
#include "ns3/internet-stack-helper.h"
#include "ns3/ipv4-address-helper.h"
#include "ns3/ipv4-list-routing-helper.h"
#include "ns3/ipv4-global-routing-helper.h"
#include "ns3/log.h"
#include "ns3/mobility-helper.h"
#include "ns3/mobility-model.h"
#include "ns3/on-off-helper.h"
#include "ns3/packet-sink-helper.h"
#include "ns3/packet-sink.h"
#include "ns3/ssid.h"
#include "ns3/string.h"
#include "ns3/tcp-westwood-plus.h"
#include "ns3/yans-wifi-channel.h"
#include "ns3/yans-wifi-helper.h"
#include "ns3/rectangle.h"
#include "ns3/aodv-module.h"
#include "ns3/olsr-module.h"
#include "ns3/netanim-module.h"
#include "ns3/core-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/network-module.h"
#include "ns3/applications-module.h"
#include "ns3/application-container.h"
#include "ns3/wifi-module.h"
#include "ns3/wifi-phy.h"
#include "ns3/internet-module.h"
#include "ns3/buildings-module.h"
#include "ns3/okumura-hata-propagation-loss-model.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/bridge-helper.h"
#include "ns3/csma-helper.h"
#include <iomanip>
#include <sstream>
#include "ns3/simulator.h"
#include "ns3/nstime.h"
#include <vector>
#include "ns3/inet-socket-address.h"
#include <algorithm>
#include <numeric>
#include "ns3/vector.h"
#include <cmath>
#include <ctime>
#include <set>
#include <algorithm>
#include <random>
#include "ns3/on-off-helper.h"
#include <chrono>

NS_LOG_COMPONENT_DEFINE("wifi-apsta");

using namespace ns3;
using namespace std;

// 应用程序开始时间
double tAppStart = 1.0;  
uint64_t lastTotalRx = 0;

std::vector<Vector> staPositions;
std::vector<uint8_t> staChannels;
std::vector<double> staSNRs;
std::vector<double> staThroughputs;
std::vector<Vector> apPositions;
std::vector<uint8_t> apChannels;
std::map<std::pair<int, int>, std::pair<double, double>> nodePairFeatures;
std::map<int, std::vector<int>> flowPath;
std::map<std::string, std::vector<uint32_t>> flowPaths;
std::map<int, double> flowSizes;
std::vector<uint32_t> queueLengths;

class ModulatedExponentialApplication : public ns3::Application
{
public:
  static TypeId GetTypeId (void);
  ModulatedExponentialApplication ();
  virtual ~ModulatedExponentialApplication ();

  void SetRemote (Address ip, uint16_t port);
  void SetPacketSize (uint32_t packetSize);
  void SetArrivalRate (double baseRate, double modulationAmplitude, double modulationPeriod);
  void Pause();
  void Resume();

private:
  virtual void StartApplication (void);
  virtual void StopApplication (void);

  void ScheduleTransmit ();
  void SendPacket ();

  Ptr<Socket> m_socket;
  Address m_peer;
  uint32_t m_packetSize;
  double m_baseRate;
  double m_modulationAmplitude;
  double m_modulationPeriod;
  EventId m_sendEvent;
  Ptr<ExponentialRandomVariable> m_arrivalTimeRandom;
  bool m_running;
  bool m_paused;
};

TypeId
ModulatedExponentialApplication::GetTypeId (void)
{
  static TypeId tid = TypeId ("ModulatedExponentialApplication")
    .SetParent<Application> ()
    .SetGroupName ("Tutorial")
    .AddConstructor<ModulatedExponentialApplication> ()
    ;
  return tid;
}

ModulatedExponentialApplication::ModulatedExponentialApplication ()
  : m_socket (0),
    m_peer (),
    m_packetSize (0),
    m_baseRate (1.0),
    m_modulationAmplitude (0.5),
    m_modulationPeriod (10.0),
    m_sendEvent (),
    m_running (false),
    m_paused (false)
{
  m_arrivalTimeRandom = CreateObject<ExponentialRandomVariable> ();
}

ModulatedExponentialApplication::~ModulatedExponentialApplication ()
{
  m_socket = 0;
}

void
ModulatedExponentialApplication::SetRemote (Address ip, uint16_t port)
{
  m_peer = InetSocketAddress (Ipv4Address::ConvertFrom(ip), port);
}

void
ModulatedExponentialApplication::SetPacketSize (uint32_t packetSize)
{
  m_packetSize = packetSize;
}

void
ModulatedExponentialApplication::SetArrivalRate (double baseRate, double modulationAmplitude, double modulationPeriod)
{
  m_baseRate = baseRate;
  m_modulationAmplitude = modulationAmplitude;
  m_modulationPeriod = modulationPeriod;
}

void
ModulatedExponentialApplication::StartApplication (void)
{
  m_running = true;
  m_socket = Socket::CreateSocket (GetNode (), UdpSocketFactory::GetTypeId ());
  m_socket->Bind ();
  m_socket->Connect (m_peer);
  SendPacket ();
}

void
ModulatedExponentialApplication::StopApplication (void)
{
  m_running = false;
  if (m_sendEvent.IsRunning ())
    {
      Simulator::Cancel (m_sendEvent);
    }

  if (m_socket)
    {
      m_socket->Close ();
    }
}

void
ModulatedExponentialApplication::SendPacket ()
{
  if (m_running && !m_paused)
    {
      Ptr<Packet> packet = Create<Packet> (m_packetSize);
      m_socket->Send (packet);

      // Calculate the current arrival rate based on the modulation
      double currentTime = Simulator::Now ().GetSeconds ();
      double currentRate = m_baseRate + m_modulationAmplitude * std::sin(2 * M_PI * currentTime / m_modulationPeriod);

      // Use the exponential distribution with the current rate
      m_arrivalTimeRandom->SetAttribute ("Mean", DoubleValue (1.0 / currentRate));
      Time nextTime = Seconds (m_arrivalTimeRandom->GetValue ());
      m_sendEvent = Simulator::Schedule (nextTime, &ModulatedExponentialApplication::SendPacket, this);
    }
}

void
ModulatedExponentialApplication::Pause()
{
  m_paused = true;
  if (m_sendEvent.IsRunning())
    {
      Simulator::Cancel(m_sendEvent);
    }
}

void
ModulatedExponentialApplication::Resume()
{
  m_paused = false;
  SendPacket();
}

class PeriodicUpdate {
    public:
    PeriodicUpdate(NodeContainer& apNodes, NodeContainer* staNodes, int nApNodes, int StaNode, 
        std::vector<Ptr<PacketSink>>& staSinks, std::vector<uint64_t>& lastTotalRxSta, 
        Ptr<FlowMonitor> flowMonitor, Ptr<Ipv4FlowClassifier> classifier,
        double pathLossExponent)
    : m_apNodes(apNodes), m_staNodes(staNodes), m_nApNodes(nApNodes), m_StaNode(StaNode),
    m_staSinks(staSinks), m_lastTotalRxSta(lastTotalRxSta), 
    m_flowMonitor(flowMonitor), m_classifier(classifier),
    m_noiseFigure(7.0), m_bandwidth(20e6), m_pathLossExponent(pathLossExponent),
    m_lastUpdateTime(Simulator::Now())
    {
    }

    void Start()
    {
        Simulator::Schedule(Seconds(1), &PeriodicUpdate::Update, this);
    }

private:
void Update()
{
    double currentTime = Simulator::Now().GetSeconds();
    if (std::fmod(currentTime, 1.0) < 0.000001) {  // Use a small threshold for float comparison
        UpdateNodeInfo();
        WriteLusaXml(currentTime);
    }
    Simulator::Schedule(Seconds(1), &PeriodicUpdate::Update, this);
}

    // 计算路径损耗的辅助函数
    double CalculatePathLoss(double distance) const {
        // 使用对数距离路径损耗模型
        double referenceDistance = 1.0;  // 参考距离，通常为1米
        double referenceLoss = 46.6777;  // 参考损耗，可以根据实际情况调整

        if (distance <= referenceDistance) {
            return referenceLoss;
        }

        return referenceLoss + 10 * m_pathLossExponent * std::log10(distance / referenceDistance);
    }

    void UpdateNodeInfo()
{
    // Clear previous data
    staPositions.clear();
    staChannels.clear();
    staSNRs.clear();
    staThroughputs.clear();
    apPositions.clear();
    apChannels.clear();
    nodePairFeatures.clear();
    queueLengths.clear();

    double throughput;
    double currentTime = Simulator::Now().GetSeconds();
    double timeDiff = currentTime - m_lastUpdateTime.GetSeconds();

    // Update STA information
    for (int i = 0; i < m_nApNodes; ++i) {
        for (uint32_t j = 0; j < m_staNodes[i].GetN(); ++j) {
            Ptr<MobilityModel> mobility = m_staNodes[i].Get(j)->GetObject<MobilityModel>();
            if (!mobility) {
                NS_LOG_ERROR("无法获取 STA " << j << " 的 MobilityModel");
                continue;
            }
            staPositions.push_back(mobility->GetPosition());

            Ptr<WifiNetDevice> dev = DynamicCast<WifiNetDevice>(m_staNodes[i].Get(j)->GetDevice(0));
            if (!dev) {
                NS_LOG_ERROR("无法获取 STA " << j << " 的 WifiNetDevice");
                continue;
            }
            Ptr<WifiPhy> phy = dev->GetPhy();
            if (!phy) {
                NS_LOG_ERROR("无法获取 STA " << j << " 的 WifiPhy");
                continue;
            }
            staChannels.push_back(phy->GetChannelNumber());

            // Calculate SINR and RSSI
            Ptr<MobilityModel> apMobility = m_apNodes.Get(i)->GetObject<MobilityModel>();
            double distance = mobility->GetDistanceFrom(apMobility);
            double txPowerDbm = phy->GetTxPowerStart();
            
            double rxPowerDbm = txPowerDbm - CalculatePathLoss(distance);
            double sinrDb = CalculateSINR(i, j, rxPowerDbm);
            staSNRs.push_back(sinrDb);

            // Calculate per-second throughput
            uint64_t totalRx = m_staSinks[m_StaNode*i+j]->GetTotalRx();
            if (timeDiff > 0) {
               throughput = (totalRx - m_lastTotalRxSta[m_StaNode*i+j]) * 8.0 / (timeDiff * 1e6);  //Mbit/s
               m_lastTotalRxSta[m_StaNode*i+j] = totalRx;
            }
            else throughput = 0.0;
            staThroughputs.push_back(throughput);
        }
    }

    // Update AP information
    for (uint32_t i = 0; i < m_apNodes.GetN(); ++i) {
        Ptr<MobilityModel> mobility = m_apNodes.Get(i)->GetObject<MobilityModel>();
        apPositions.push_back(mobility->GetPosition());

        Ptr<WifiNetDevice> dev = GetWifiNetDevice(m_apNodes.Get(i));
        Ptr<WifiPhy> phy = dev->GetPhy();
        apChannels.push_back(phy->GetChannelNumber());

        // 获取MAC队列长度
        Ptr<ApWifiMac> apMac = DynamicCast<ApWifiMac>(dev->GetMac());
        if (apMac) {
            uint32_t totalQueueLength = 0;
            // 获取所有接入类别的队列长度
            for (uint8_t ac = 0; ac < 4; ac++) {
                Ptr<QosTxop> qosTxop = apMac->GetQosTxop(static_cast<AcIndex>(ac));
                if (qosTxop) {
                    totalQueueLength += qosTxop->GetWifiMacQueue()->GetNPackets();
                }
            }
            queueLengths.push_back(totalQueueLength);
            std::cout << "AP " << i << " 总队列长度: " << totalQueueLength << std::endl;
        } else {
            NS_LOG_ERROR("无法获取 AP " << i << " 的 ApWifiMac");
            queueLengths.push_back(0);
        }
    }

    // Update node pair distances
    for (size_t i = 0; i < apPositions.size(); ++i) {
        Ptr<MobilityModel> a_mobility = m_apNodes.Get(i)->GetObject<MobilityModel>();
        const Vector& apPos = apPositions[i];
    
        // AP与其他AP的距离
        for (size_t j = i + 1; j < apPositions.size(); ++j) {
            const Vector& otherApPos = apPositions[j];
            double apdistance = CalculateDistance(apPos, otherApPos);
            
            // Calculate INR
            Ptr<WifiNetDevice> dev = GetWifiNetDevice(m_apNodes.Get(i));
            Ptr<WifiPhy> phy = dev->GetPhy();
            double txPower = phy->GetTxPowerStart();
            double pathLoss = CalculatePathLoss(apdistance);
            double interferenceDbm = txPower - pathLoss;
            double noiseFloorDbm = CalculateNoiseFloor();
            double noisePower = std::pow(10, noiseFloorDbm / 10);
            double inr = 10 * std::log10(std::pow(10, interferenceDbm / 10) / noisePower);

            nodePairFeatures[std::make_pair(i, j)] = std::make_pair(apdistance, inr);
        }

        // AP与同一网络中STA的距离
        for (size_t k = 0; k < m_StaNode; ++k) {
            Ptr<MobilityModel> apMobility = m_apNodes.Get(i)->GetObject<MobilityModel>();
            Ptr<WifiNetDevice> dev = GetWifiNetDevice(m_apNodes.Get(i));
            Ptr<WifiPhy> phy = dev->GetPhy();
            double txPowerDbm = phy->GetTxPowerStart();
            
            const Vector& staPos = staPositions[i * m_StaNode + k];
            double stadistance = CalculateDistance(apPos, staPos);
            double rssi = txPowerDbm - CalculatePathLoss(stadistance);

            nodePairFeatures[std::make_pair(i, i * m_StaNode + k + apPositions.size())] = std::make_pair(stadistance, rssi);
        }
    }

    // Update flow information
    UpdateFlowInfo(m_flowMonitor, m_classifier);
    m_lastUpdateTime = Simulator::Now();
}


    void WriteLusaXml(double time)
    {
        std::ofstream file("lusa6.xml", std::ios::app);
        if (!file.is_open()) {
            NS_LOG_ERROR("Failed to open lusa.xml for writing");
            return;
        }
        int timeStep = (static_cast<int>(time) % 10) + 1;
        file << "  <simulation time=\"" << std::fixed << std::setprecision(2) << timeStep << "\">\n";

        // Write AP node information
        for (size_t i = 0; i < apPositions.size(); ++i) {
            file << "    <node id=\"" << i <<"\" "
                 << " node_type=\"0\" "
                 << "position=\"" << apPositions[i].x << "," << apPositions[i].y << "," << apPositions[i].z << "\" "
                 << "channel=\"" << static_cast<int>(apChannels[i]) << "\" "
                 << "snr=\"0" << "\" "
                 << "queue=\"" << queueLengths[i] << "\"/>\n";
        }

        // Write STA node information
        for (size_t i = 0; i < staPositions.size(); ++i) {
            file << "    <node id=\"" << i+m_nApNodes << "\""
                 << " node_type=\"1\" "
                 << "position=\"" << staPositions[i].x << "," << staPositions[i].y << "," << staPositions[i].z << "\" "
                 << "channel=\"" << static_cast<int>(staChannels[i]) << "\" "
                 << "snr=\"" << staSNRs[i] << "\" "
                 << "queue=\"0" << "\" "
                 << "throughput=\"" << staThroughputs[i] << "\"/>\n";
        }

        // Write network grouping information
        for (size_t i = 0; i < apPositions.size(); ++i) {
           file << "    <network id=\"" << i << "\" "
           <<"node="<< "\"";
           file <<  i << ",";
           for (size_t j = i * m_StaNode; j < (i + 1) * m_StaNode; ++j) {
              if (j > i * m_StaNode) file << ",";
              file << j + m_nApNodes ;
           }
           file << "\"/>\n";
        }
        
        // Write flow information
        for (const auto& flow : flowPath) {
            file << "    <flow path=\"";
            for (size_t i = 0; i < flow.second.size(); ++i) {
                if (i > 0) file << ",";
                file << flow.second[i];
            }
            file << "\" size=\"" << flowSizes[flow.first] << "\"/>\n";
        }

        // Write node pair distances
        for (const auto& pair : nodePairFeatures) {

            if(pair.first.first < m_nApNodes && pair.first.second < m_nApNodes){
                file << "    <distance node=\"" <<"(" <<pair.first.first << "," << pair.first.second << ")" <<"\" "
                     << "feature=\"" << "(" <<"0"<<","<<pair.second.first << "," << pair.second.second << ","  << "0"<<")"<<"\"/>\n";
            }
            else {
                file << "    <distance node=\"" <<"(" <<pair.first.first << "," << pair.first.second << ")" <<"\" "
                << "feature=\"" << "(" <<"1"<<","<<pair.second.first << "," << "0" << ","<< pair.second.second <<")"<<"\"/>\n";
            }
        }

        file << "  </simulation>\n\n";
        file.close();
    }

    double CalculateSINR(int apIndex, int staIndex, double rxPowerDbm)
    {
        double totalInterference = 0.0;
        Ptr<MobilityModel> staMobility = m_staNodes[apIndex].Get(staIndex)->GetObject<MobilityModel>();

        for (int i = 0; i < m_nApNodes; ++i) {
            if (i != apIndex) {
                Ptr<MobilityModel> otherApMobility = m_apNodes.Get(i)->GetObject<MobilityModel>();
                Ptr<WifiNetDevice> apDev = GetWifiNetDevice(m_apNodes.Get(i));
                double txPowerDbm = apDev->GetPhy()->GetTxPowerStart();
                double distance = otherApMobility->GetDistanceFrom(staMobility);
                double pathLoss = CalculatePathLoss(distance);
                double interferenceDbm = txPowerDbm - pathLoss;
                totalInterference += std::pow(10, interferenceDbm / 10);
            }
        }

        double noiseFloorDbm = CalculateNoiseFloor();
        double signalPower = std::pow(10, rxPowerDbm / 10);
        double noisePower = std::pow(10, noiseFloorDbm / 10);
        double sinrLinear = signalPower / (totalInterference + noisePower);
        return 10 * std::log10(sinrLinear);
    }

    double CalculateNoiseFloor()
    {
        return -174 + 10 * std::log10(m_bandwidth) + m_noiseFigure;
    }

    void UpdateFlowInfo(Ptr<FlowMonitor> flowMonitor, Ptr<Ipv4FlowClassifier> classifier)
    {
        double currentTime = Simulator::Now().GetSeconds();
        double timeDiff = currentTime - m_lastUpdateTime.GetSeconds();

        std::map<FlowId, FlowMonitor::FlowStats> stats = flowMonitor->GetFlowStats();
        for (std::map<FlowId, FlowMonitor::FlowStats>::const_iterator i = stats.begin(); i != stats.end(); ++i)
        {
            Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow(i->first);

            std::stringstream ss;
            ss << t.sourceAddress << ":" << t.destinationAddress;
            std::string flowId = ss.str();
        
            std::vector<int> path;
            if (flowPaths.find(flowId) != flowPaths.end()) {
                std::vector<uint32_t> uniqueNodes;
                std::set<uint32_t> seenNodes;
            
                for (const auto &nodeId : flowPaths[flowId]) {
                    if (seenNodes.insert(nodeId).second) {
                        uniqueNodes.push_back(nodeId);
                    }
                }
            
                for (size_t j = 0; j < uniqueNodes.size(); ++j) {
                    path.push_back(uniqueNodes[j]);
                }
            } 
            flowPath[i->first] = path;

            if (timeDiff > 0 && i->second.txPackets > 0) {
                // 计算每秒的流量，使用发送的字节数
                double throughput = (i->second.txBytes - m_lastFlowTxBytes[i->first]) * 8.0 / (timeDiff * 1000000); // Mbit/s
                flowSizes[i->first] = throughput;
                m_lastFlowTxBytes[i->first] = i->second.txBytes;
            } else {
                flowSizes[i->first] = 0;
            }
        }
    
        m_lastUpdateTime = Simulator::Now();
    }


    Ptr<WifiNetDevice> GetWifiNetDevice(Ptr<Node> node)
    {
        for (uint32_t i = 0; i < node->GetNDevices(); ++i)
        {
            Ptr<WifiNetDevice> dev = DynamicCast<WifiNetDevice>(node->GetDevice(i));
            if (dev) return dev;
        }
        return nullptr;
    }

    NodeContainer& m_apNodes;
    NodeContainer* m_staNodes;
    int m_nApNodes;
    int m_StaNode;
    std::vector<Ptr<PacketSink>>& m_staSinks;
    std::vector<uint64_t>& m_lastTotalRxSta;
    Ptr<FlowMonitor> m_flowMonitor;
    Ptr<Ipv4FlowClassifier> m_classifier;
    double m_noiseFigure;
    double m_bandwidth;
    double m_pathLossExponent;
    Time m_lastUpdateTime;
    std::map<FlowId, uint64_t> m_lastFlowTxBytes;

};

/*****sta通信对*****/
int CountPair(std::set<std::pair<int, int>> pairs, int node)
{
    int i = 0;
    for (auto it = pairs.begin(); it != pairs.end(); ++it)
    {
        if (it->first == node || it->second == node)
            i++;
    }
    return i;
}

void WriteNodePositionsToFile(std::ofstream& outFile, NodeContainer& nodes, const std::string& nodeType) {
    outFile << nodeType << " Node Positions:" << std::endl;
    for (uint32_t i = 0; i < nodes.GetN(); ++i) {
        Ptr<MobilityModel> mobility = nodes.Get(i)->GetObject<MobilityModel>();
        Vector pos = mobility->GetPosition();
        outFile << "Node " << nodes.Get(i)->GetId() << ": x=" << pos.x << ", y=" << pos.y << ", z=" << pos.z << std::endl;
    }
    outFile << std::endl;
}


void MacRxTrace(std::string context, Ptr<const Packet> packet) {
    std::cout << "Time: " << Simulator::Now().GetSeconds() 
              << "s MAC RX: " << context 
              << " Packet size: " << packet->GetSize() 
              << " bytes" << std::endl;
}

void MacTxTrace(std::string context, Ptr<const Packet> packet) {
    std::cout << "Time: " << Simulator::Now().GetSeconds() 
              << "s MAC TX: " << context 
              << " Packet size: " << packet->GetSize() 
              << " bytes" << std::endl;
}


// 用于跟踪WiFi数据包的函数
void TraceWifiPacket(std::string context, Ptr<const Packet> packet)
{
    Ipv4Header ipHeader;
    packet->PeekHeader(ipHeader);

    std::stringstream ss;
    ss << ipHeader.GetSource() << ":" << ipHeader.GetDestination();
    std::string flowId = ss.str();

    // 从上下文字符串中提取节点ID
    size_t pos = context.find("/NodeList/");
    if (pos != std::string::npos) {
        std::string nodeIdStr = context.substr(pos + 10);
        pos = nodeIdStr.find("/");
        if (pos != std::string::npos) {
            nodeIdStr = nodeIdStr.substr(0, pos);
            uint32_t nodeId = std::stoi(nodeIdStr);
            if (flowPaths[flowId].empty() || flowPaths[flowId].back() != nodeId) {
                flowPaths[flowId].push_back(nodeId);
            }
        }
    }

    std::cout << "Trace WiFi: " << context << " packet for flow " << flowId << std::endl;
}

// 用于跟踪IP层数据包的函数
void TraceIpPacket(std::string context, Ptr<const Packet> packet, Ptr<Ipv4> ipv4, uint32_t interface)
{
    Ipv4Header ipHeader;
    packet->PeekHeader(ipHeader);

    std::stringstream ss;
    ss << ipHeader.GetSource() << ":" << ipHeader.GetDestination();
    std::string flowId = ss.str();

    uint32_t nodeId = ipv4->GetObject<Node>()->GetId();
    
    if (flowPaths[flowId].empty() || flowPaths[flowId].back() != nodeId) {
        flowPaths[flowId].push_back(nodeId);
    }

    std::cout << "Trace IP: Node " << nodeId << " " << context << " packet for flow " << flowId << std::endl;
}


class SnrCalculator
{
public:
    SnrCalculator(NodeContainer apNodes, NodeContainer* staNodes, uint32_t numberOfAp, 
                  YansWifiPhyHelper wifiPhy, std::ofstream& outFile)
        : m_apNodes(apNodes), m_staNodes(staNodes), m_numberOfAp(numberOfAp), 
          m_wifiPhy(wifiPhy), m_outFile(outFile)
    {}

    void Calculate()
    {
        CalculateStaSnr();
        CalculateApInr();
    }

private:
    void CalculateStaSnr()
    {
        m_outFile << "\n=== STA 节点的信噪比(SNR) ===" << std::endl;

        for (uint32_t apIndex = 0; apIndex < m_numberOfAp; ++apIndex) {
            Ptr<Node> apNode = m_apNodes.Get(apIndex);
            if (!apNode) {
                m_outFile << "Error: AP node " << apIndex << " is null" << std::endl;
                continue;
            }

            Ptr<WifiNetDevice> apDev = GetWifiNetDevice(apNode);
            if (!apDev) {
                m_outFile << "Error: Unable to get WifiNetDevice for AP " << apIndex << std::endl;
                continue;
            }

            Ptr<WifiPhy> apPhy = apDev->GetPhy();
            if (!apPhy) {
                m_outFile << "Error: Unable to get WifiPhy for AP " << apIndex << std::endl;
                continue;
            }

            Ptr<MobilityModel> apMobility = apNode->GetObject<MobilityModel>();
            if (!apMobility) {
                m_outFile << "Error: Unable to get MobilityModel for AP " << apIndex << std::endl;
                continue;
            }

            double txPowerDbm = apPhy->GetTxPowerStart();

            NodeContainer& associatedStaNodes = m_staNodes[apIndex];
            for (uint32_t j = 0; j < associatedStaNodes.GetN(); ++j) {
                CalculateSnrForSta(apIndex, j, associatedStaNodes.Get(j), apMobility, txPowerDbm);
            }
        }
    }

    void CalculateApInr()
    {
        m_outFile << "\n=== AP 之间的干扰噪声比(INR) ===" << std::endl;

        for (uint32_t i = 0; i < m_numberOfAp; ++i) {
            for (uint32_t j = i + 1; j < m_numberOfAp; ++j) {
                Ptr<Node> apNode1 = m_apNodes.Get(i);
                Ptr<Node> apNode2 = m_apNodes.Get(j);

                Ptr<MobilityModel> mobility1 = apNode1->GetObject<MobilityModel>();
                Ptr<MobilityModel> mobility2 = apNode2->GetObject<MobilityModel>();

                if (!mobility1 || !mobility2) {
                    m_outFile << "Error: Unable to get MobilityModel for AP " << i << " or " << j << std::endl;
                    continue;
                }

                Ptr<WifiNetDevice> dev1 = GetWifiNetDevice(apNode1);
                Ptr<WifiNetDevice> dev2 = GetWifiNetDevice(apNode2);

                if (!dev1 || !dev2) {
                    m_outFile << "Error: Unable to get WifiNetDevice for AP " << i << " or " << j << std::endl;
                    continue;
                }

                Ptr<WifiPhy> phy1 = dev1->GetPhy();
                Ptr<WifiPhy> phy2 = dev2->GetPhy();

                if (!phy1 || !phy2) {
                    m_outFile << "Error: Unable to get WifiPhy for AP " << i << " or " << j << std::endl;
                    continue;
                }

                double distance = mobility1->GetDistanceFrom(mobility2);
                double txPower1 = phy1->GetTxPowerStart();
                double txPower2 = phy2->GetTxPowerStart();
                double rxSensitivity = phy1->GetRxSensitivity();

                // 简化的路径损耗模型
                double pathLoss = 20 * log10(distance) + 40.0;

                // 计算干扰功率
                double interference1 = txPower2 - pathLoss;
                double interference2 = txPower1 - pathLoss;

                // 假设噪声功率等于接收灵敏度
                double noisePower = rxSensitivity;

                // 计算 INR
                double inr1 = interference1 - noisePower;
                double inr2 = interference2 - noisePower;

                m_outFile << "AP " << i << " - AP " << j << ": "
                          << "距离 = " << distance << " m, "
                          << "INR (AP" << i << " -> AP" << j << ") = " << inr1 << " dB, "
                          << "INR (AP" << j << " -> AP" << i << ") = " << inr2 << " dB" << std::endl;
            }
        }
    }

    void CalculateSnrForSta(uint32_t apIndex, uint32_t staIndex, Ptr<Node> staNode, 
                            Ptr<MobilityModel> apMobility, double txPowerDbm)
    {
        if (!staNode) {
        m_outFile << "Error: STA node " << staIndex << " for AP " << apIndex << " is null" << std::endl;
        return;
        }

        Ptr<WifiNetDevice> staDev = nullptr;
        for (uint32_t i = 0; i < staNode->GetNDevices(); ++i) {
            staDev = DynamicCast<WifiNetDevice>(staNode->GetDevice(i));
            if (staDev) break;
        }

        if (!staDev) {
            m_outFile << "Error: Unable to get WifiNetDevice for STA " << staIndex << " of AP " << apIndex << std::endl;
            return;
        }

    Ptr<WifiPhy> staPhy = staDev->GetPhy();
        if (!staPhy) {
            m_outFile << "Error: Unable to get WifiPhy for STA " << staIndex << " of AP " << apIndex << std::endl;
            return;
        }

    Ptr<MobilityModel> staMobility = staNode->GetObject<MobilityModel>();
        if (!staMobility) {
            m_outFile << "Error: Unable to get MobilityModel for STA " << staIndex << " of AP " << apIndex << std::endl;
            return;
        }

        double distance = staMobility->GetDistanceFrom(apMobility);
        double rxSensitivityDbm = staPhy->GetRxSensitivity();
        double noisePowerDbm = rxSensitivityDbm;  // 假设噪声功率等于接收灵敏度
    
        // 使用简化的路径损耗模型
        double pathLossDb = 20 * log10(distance) + 40.0;
    
        // 计算接收信号强度 (RSS)
        double rssDbm = txPowerDbm - pathLossDb;
    
        // 计算信噪比 (SNR)
        double snrDb = rssDbm - noisePowerDbm;

        m_outFile << "AP " << apIndex << " - STA " << staIndex << ": "
              << "距离 = " << std::fixed << std::setprecision(2) << distance << " m, "
              << "AP发射功率 = " << txPowerDbm << " dBm, "
              << "接收信号强度(RSS) = " << std::setprecision(2) << rssDbm << " dBm, "
              << "STA接收灵敏度 = " << rxSensitivityDbm << " dBm, "
              << "噪声功率 = " << noisePowerDbm << " dBm, "
              << "SNR = " << std::setprecision(2) << snrDb << " dB" << std::endl;
        }

        Ptr<WifiNetDevice> GetWifiNetDevice(Ptr<Node> node)
       {
           for (uint32_t i = 0; i < node->GetNDevices(); ++i) {
               Ptr<WifiNetDevice> dev = DynamicCast<WifiNetDevice>(node->GetDevice(i));
               if (dev) return dev;
            }
            return nullptr;
        }

        NodeContainer m_apNodes;
        NodeContainer* m_staNodes;
        uint32_t m_numberOfAp;
        YansWifiPhyHelper m_wifiPhy;
        std::ofstream& m_outFile;
        Ptr<FlowMonitor> m_flowMonitor;
        Ptr<Ipv4FlowClassifier> m_classifier;
};


class ChannelInfoPrinter
{
public:
    ChannelInfoPrinter(NodeContainer& apNodes, NodeContainer* staNodes, int nApNodes, int StaNode, std::ofstream& outFile)
        : m_apNodes(apNodes), m_staNodes(staNodes), m_nApNodes(nApNodes), m_StaNode(StaNode), m_outFile(outFile)
    {}

    void PrintInfo()
{
    m_outFile << "\n=== " << Simulator::Now().GetSeconds() << "秒时的信道信息 ===" << std::endl;

    // 打印AP的信道信息
    for (uint32_t i = 0; i < m_apNodes.GetN(); ++i) {
        PrintNodeInfo(m_apNodes.Get(i), "AP", i);
    }

    // 打印STA的信道信息
    for (int i = 0; i < m_nApNodes; ++i) {
        for (int j = 0; j < m_StaNode; ++j) {
            PrintNodeInfo(m_staNodes[i].Get(j), "STA", i * m_StaNode + j);
        }
    }
}

private:
    void PrintNodeInfo(Ptr<Node> node, const std::string& nodeType, int index)
{
    Ptr<WifiNetDevice> dev = nullptr;
    for (uint32_t i = 0; i < node->GetNDevices(); ++i) {
        dev = DynamicCast<WifiNetDevice>(node->GetDevice(i));
        if (dev) break;
    }
    if (dev) {
        Ptr<WifiPhy> phy = dev->GetPhy();
        uint8_t channelNumber = phy->GetChannelNumber();
        uint16_t channelWidth = phy->GetChannelWidth();
        uint32_t frequency = phy->GetFrequency();
        
        // 打印当前信道信息
        m_outFile << nodeType << " " << index << ": "
                  << "主信道: " << static_cast<int>(channelNumber) << ", "
                  << "中心频率: " << frequency << " MHz, "
                  << "信道宽度: " << channelWidth << " MHz"
                  << std::endl;
    }
}
    NodeContainer& m_apNodes;
    NodeContainer* m_staNodes;
    int m_nApNodes;
    int m_StaNode;
    std::ofstream& m_outFile;
};

//动态信道分配方案
class DynamicChannelAllocator
{
public:

    DynamicChannelAllocator(NodeContainer& apNodes, NodeContainer* staNodes, int nApNodes, int StaNode, 
                            YansWifiPhyHelper& wifiPhy, std::vector<uint32_t>& availableChannels,
                            Ptr<FlowMonitor> flowMonitor, Ptr<Ipv4FlowClassifier> classifier,
                            double pathLossExponent, double txPower, double rxTensity)
        : m_apNodes(apNodes), m_staNodes(staNodes), m_nApNodes(nApNodes), m_StaNode(StaNode),
          m_wifiPhy(wifiPhy), m_availableChannels(availableChannels),
          m_flowMonitor(flowMonitor), m_classifier(classifier), m_pathLossExponent(pathLossExponent),
          m_txpower(txPower), m_rxtensity(rxTensity)
    {
        m_channelAssignments.resize(nApNodes);
        std::fill(m_channelAssignments.begin(), m_channelAssignments.end(), 0);
    }

    void AllocateChannels()
    {
        for (int i = 0; i < m_nApNodes; ++i)
        {
            uint32_t bestChannel = FindBestChannel(i);
            AssignChannel(i, bestChannel); 
        }

    }

private:

    double CalculateAverageSnr(int apIndex)
{
    double totalSnr = 0.0;
    int count = 0;

    Ptr<WifiNetDevice> apDev = GetWifiNetDevice(m_apNodes.Get(apIndex));
    if (!apDev) return 0.0;

    Ptr<WifiPhy> apPhy = apDev->GetPhy();
    Ptr<MobilityModel> apMobility = m_apNodes.Get(apIndex)->GetObject<MobilityModel>();

    for (int i = 0; i < m_StaNode; ++i) {
        Ptr<WifiNetDevice> staDev = GetWifiNetDevice(m_staNodes[apIndex].Get(i));
        if (!staDev) continue;

        Ptr<WifiPhy> staPhy = staDev->GetPhy();
        Ptr<MobilityModel> staMobility = m_staNodes[apIndex].Get(i)->GetObject<MobilityModel>();

        double distance = apMobility->GetDistanceFrom(staMobility);
        double txPowerDbm = apPhy->GetTxPowerStart();
        double rxSensitivityDbm = staPhy->GetRxSensitivity();
        
        // 使用简化的路径损耗模型
        double pathLossDb = 20 * log10(distance) + 40.0;
        
        // 计算接收信号强度 (RSS)
        double rssDbm = txPowerDbm - pathLossDb;
        
        // 计算信噪比 (SNR)
        double snrDb = rssDbm - rxSensitivityDbm;

        totalSnr += snrDb;
        count++;
    }

    return (count > 0) ? (totalSnr / count) : 0.0;
}

    double CalculateNetworkTraffic(int apIndex)
{
    double totalTraffic = 0.0;
    
    m_flowMonitor->CheckForLostPackets();
     std::map<FlowId, FlowMonitor::FlowStats> stats = m_flowMonitor->GetFlowStats();

     for (std::map<FlowId, FlowMonitor::FlowStats>::const_iterator i = stats.begin(); i != stats.end(); ++i) {
         Ipv4FlowClassifier::FiveTuple t = m_classifier->FindFlow(i->first);
        
         // 检查流是否与此AP相关
         if (IsFlowRelatedToAp(t, apIndex)) {
             // 计算此流的吞吐量（Mbps）
             double throughput = i->second.rxBytes * 8.0 / (i->second.timeLastRxPacket.GetSeconds() - i->second.timeFirstTxPacket.GetSeconds()) / 1000000;
             totalTraffic += throughput;
        }
    }

    return totalTraffic;
}

    // 在 DynamicChannelAllocator 类中添加这个辅助方法
    bool IsInSameSubnet(Ipv4Address addr1, Ipv4Address addr2, Ipv4Mask mask)
    {
    return (addr1.Get() & mask.Get()) == (addr2.Get() & mask.Get());
    }

    bool IsFlowRelatedToAp(const Ipv4FlowClassifier::FiveTuple& t, int apIndex)
    {
    // 获取AP的IP地址范围
    std::stringstream ss;
    ss << "10.1." << apIndex + 1 << ".0";
    Ipv4Address apNetwork(ss.str().c_str());
    Ipv4Mask apMask("255.255.255.0");

    // 检查源地址或目标地址是否在AP的网络范围内
    return IsInSameSubnet(apNetwork, t.sourceAddress, apMask) ||
           IsInSameSubnet(apNetwork, t.destinationAddress, apMask);
    }

    uint8_t FindBestChannel(int apIndex)
    {
        double bestScore = -std::numeric_limits<double>::infinity();
        uint32_t bestChannel = 0;

        for (uint32_t channel : m_availableChannels)
        {
            double score = CalculateChannelScore(apIndex, channel);
            if (score > bestScore)
            {
                bestScore = score;
                bestChannel = channel;
            }
        }

        return bestChannel;
    }


    double CalculateChannelScore(int apIndex, uint8_t channel)
    {
        double snr = CalculateAverageSnr(apIndex);
        double traffic = CalculateNetworkTraffic(apIndex);
        double interference = CalculateInterference(apIndex, channel);

        // 归一化各个指标
        double normalizedSnr = snr / 100.0;  // 假设最大SNR为100
        double normalizedTraffic = 1.0 - (traffic / 100.0);  // 假设最大流量为100Mbps，流量越小越好
        double normalizedInterference = 1.0 - (interference / m_nApNodes);  // 干扰归一化到[0,1]区间

        // 权重可以根据需要调整
        double weightSnr = 0.4;
        double weightTraffic = 0.3;
        double weightInterference = 0.3;

        return weightSnr * normalizedSnr + weightTraffic * normalizedTraffic + weightInterference * normalizedInterference;
    }

    double CalculateInterference(int apIndex, uint8_t channel)
    {
        int interferenceCount = 0;
        for (int i = 0; i < m_nApNodes; ++i)
        {
            if (i != apIndex && m_channelAssignments[i] == channel)
            {
                ++interferenceCount;
            }
        }
        return interferenceCount;
    }

    void AssignChannel(int apIndex, uint32_t channel)
{
    if (apIndex < 0 || static_cast<size_t>(apIndex) >= m_apNodes.GetN()) {
        std::cerr << "Invalid AP index: " << apIndex << std::endl;
        return;
    }

    m_channelAssignments[apIndex] = channel;

    // 获取AP的WifiNetDevice
    Ptr<WifiNetDevice> apDev = GetWifiNetDevice(m_apNodes.Get(apIndex));
    if (!apDev) {
        std::cerr << "Failed to get WifiNetDevice for AP " << apIndex << std::endl;
        return;
    }

    // 获取AP的Phy
    Ptr<WifiPhy> apPhy = apDev->GetPhy();
    if (!apPhy) {
        std::cerr << "Failed to get WifiPhy for AP " << apIndex << std::endl;
        return;
    }

    // 创建新的Channel配置
    Ptr<YansWifiChannel> newChannel = CreateObject<YansWifiChannel> ();
   
    // 设置新Channel的属性
    // Ptr<PropagationLossModel> lossModel = CreateObject<FriisPropagationLossModel> ();
    // Ptr<PropagationDelayModel> delayModel = CreateObject<ConstantSpeedPropagationDelayModel> ();
    // newChannel->SetPropagationLossModel(lossModel);
    // newChannel->SetPropagationDelayModel(delayModel);
    Ptr<PropagationLossModel> lossModel = CreateObject<LogDistancePropagationLossModel> ();
    Ptr<LogDistancePropagationLossModel> logDistanceModel = DynamicCast<LogDistancePropagationLossModel>(lossModel);
    if (logDistanceModel)
    {
        logDistanceModel->SetPathLossExponent(m_pathLossExponent);
    }
    newChannel->SetPropagationLossModel(lossModel);
    Ptr<PropagationDelayModel> delayModel = CreateObject<ConstantSpeedPropagationDelayModel> ();
    newChannel->SetPropagationDelayModel(delayModel);

    // 设置操作信道
    uint8_t channelNumber = static_cast<uint32_t>(channel);
    uint16_t width = 20; // 20 MHz 带宽
    WifiPhyBand band = WIFI_PHY_BAND_5GHZ;

    // 使用传入的channel作为主信道
    WifiPhy::ChannelTuple channelTuple(channelNumber, width, band, 0);

    // 更新AP的PHY配置
    Ptr<YansWifiPhy> apYansPhy = DynamicCast<YansWifiPhy>(apPhy);
    if (apYansPhy) {
        apYansPhy->SetChannel(newChannel);
        apYansPhy->SetOperatingChannel(channelTuple);
        apYansPhy->SetTxPowerStart(m_txpower);
        apYansPhy->SetTxPowerEnd(m_txpower);
        apYansPhy->SetRxSensitivity(m_rxtensity);
    } else {
        std::cerr << "Failed to cast WifiPhy to YansWifiPhy for AP " << apIndex << std::endl;
        return;
    }

    // 更新与该AP关联的STA节点的信道
    for (uint32_t j = 0; j < m_staNodes[apIndex].GetN(); ++j)
    {
        Ptr<Node> staNode = m_staNodes[apIndex].Get(j);
        Ptr<WifiNetDevice> staDev = GetWifiNetDevice(staNode);
        if (staDev)
        {
            Ptr<WifiPhy> staPhy = staDev->GetPhy();
            Ptr<YansWifiPhy> staYansPhy = DynamicCast<YansWifiPhy>(staPhy);
            if (staYansPhy) {
                staYansPhy->SetChannel(newChannel);
                staYansPhy->SetOperatingChannel(channelTuple);
            } else {
                std::cerr << "Failed to cast WifiPhy to YansWifiPhy for STA " << j << " of AP " << apIndex << std::endl;
            }
        }
    }
}


    Ptr<WifiNetDevice> GetWifiNetDevice(Ptr<Node> node)
    {
        for (uint32_t i = 0; i < node->GetNDevices(); ++i)
        {
            Ptr<WifiNetDevice> dev = DynamicCast<WifiNetDevice>(node->GetDevice(i));
            if (dev) return dev;
        }
        return nullptr;
    }

    Ptr<FlowMonitor> m_flowMonitor;
    FlowMonitorHelper m_flowHelper;
    Ptr<Ipv4FlowClassifier> m_classifier;
    NodeContainer& m_apNodes;
    NodeContainer* m_staNodes;
    int m_nApNodes;
    int m_StaNode;
    YansWifiPhyHelper& m_wifiPhy;
    double m_pathLossExponent;
    std::vector<uint32_t>& m_availableChannels;
    std::vector<uint32_t> m_channelAssignments;
    double m_rxtensity;
    double m_txpower;

};

int
main(int argc, char* argv[])
{

    uint32_t payloadSize = 1472;           /* Transport layer payload size in bytes. */
    std::string dataRate = "100Mbps";      /* Application layer datarate. */
    std::string phyRate = "HtMcs7";        /* Physical layer bitrate. */
    std::map<uint32_t, std::vector<uint32_t>> flowPaths;
    Config::SetDefault("ns3::WifiMacQueue::MaxSize", QueueSizeValue(QueueSize("100000p")));
    double simulationTime = 21;            /* Simulation time in seconds. */
    bool pcapTracing = false;              /* PCAP Tracing is enabled or not. */

    // 使用当前时间作为随机数生成器的种子
    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::default_random_engine gen(seed);
    std::uniform_real_distribution<double> txPowerDist(10.0, 30.0);  // 发射功率范围：0 dBm to 30 dBm
    std::uniform_real_distribution<double> rxSensitivityDist(-110.0, -80.0);  // 接收灵敏度范围：-110 dBm to -70 dBm
    std::uniform_real_distribution<double> pathLossExponentDist(2.0, 4.0);  // 路径损耗指数范围：2.0 to 5.0
    double txPower=txPowerDist(gen);
    std::uniform_real_distribution<double> nApNodesDist(8.0, 12.0); 
    std::uniform_real_distribution<double> StaNodeDist(12.0, 16.0);  
    int nApNodes = 10;
    int StaNode = 10;
    int nStaNodes = 100;
    std::uniform_real_distribution<double> nS2SDist(50, 100);  
    int nS2S = nS2SDist(gen);

    NodeContainer apNodes;
    apNodes.Create(nApNodes);

    NodeContainer staNodes[nApNodes];
    for (int i = 0; i < nApNodes; ++i) {
        staNodes[i].Create(StaNode);
    }

    /* Mobility model */
    MobilityHelper apMobility;
    MobilityHelper staMobility;
    int32_t length = 10;

    // sta，RandomRectanglePositionAllocator是初始化位置在一个矩形，变动位置
    // 设置AP节点的固定位置
    Ptr<ListPositionAllocator> positionAlloc = CreateObject<ListPositionAllocator>();
    int nodesPerRow = (nApNodes / 3) +1 ;
    double yPositions[3] = {20.0, 40.0, 60.0};  // 三行AP节点的y坐标

    for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < nodesPerRow; ++i) {
            positionAlloc->Add(Vector(20.0 * (i + 1), yPositions[row], 10.0));
        }
    }

    // 处理可能的余数
    int remainingNodes = nApNodes % 4;
    for (int i = 0; i <= remainingNodes; ++i) {
        positionAlloc->Add(Vector(20.0 * (i + 1), yPositions[2], 10.0));
    }
    apMobility.SetPositionAllocator(positionAlloc);
    apMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    apMobility.Install(apNodes);

    unsigned int runNumber = (unsigned int)time(NULL);
    RngSeedManager::SetSeed(runNumber);
    RngSeedManager::SetRun(runNumber);

    // 设置sta节点的位置
    for (int i = 0; i < nApNodes; ++i) {
        staMobility.SetPositionAllocator("ns3::RandomBoxPositionAllocator",
                                        "X", StringValue("ns3::UniformRandomVariable[Min=" + std::to_string(2*(i%4+1) * length - length) + "|Max=" + std::to_string(2*(i%4+1) * length + length) + "]"),
                                        "Y", StringValue("ns3::UniformRandomVariable[Min=" + std::to_string(2*(i/4+1) * length - length) + "|Max=" + std::to_string(2*(i/4+1) * length + length) + "]"),
                                        "Z", StringValue("ns3::ConstantRandomVariable[Constant=10.0]"));
        
        staMobility.SetMobilityModel("ns3::RandomWalk2dMobilityModel",
                                    "Bounds", RectangleValue(Rectangle(2*(i%4+1) * length - length, 2*(i%4+1) * length + length, 2*(i/4+1) * length - length, 2*(i/4+1) * length + length)),
                                    "Speed", StringValue("ns3::UniformRandomVariable[Min=1.0|Max=2.0]"),
                                    "Direction", StringValue("ns3::UniformRandomVariable[Min=0.0|Max=6.28318530718]"));
        
        staMobility.Install(staNodes[i]);
    }

    //初始化物理层
    //创建信道
    YansWifiChannelHelper wifiChannel;
    wifiChannel.SetPropagationDelay ("ns3::ConstantSpeedPropagationDelayModel");
    std::vector<uint32_t> availableChannels = {36, 40, 44, 48, 52, 56, 60, 64};
    wifiChannel.AddPropagationLoss("ns3::LogDistancePropagationLossModel",
        "Exponent", DoubleValue(pathLossExponentDist(gen)),
        "ReferenceDistance", DoubleValue(1.0),
        "ReferenceLoss", DoubleValue(46.6777));//ns3::FriisPropagationLossModel
    

    //创建物理层
    YansWifiPhyHelper wifiPhy;                      
    wifiPhy.SetChannel(wifiChannel.Create()); 
    wifiPhy.Set ("ChannelSettings", StringValue ("{0, 20, BAND_5GHZ, 0}"));//中心频率自动，20Mhz带宽，5Ghz频段，主信道自动

    // 设置发射功率和接收灵敏度
    wifiPhy.Set("TxPowerStart", DoubleValue(txPower));
    wifiPhy.Set("TxPowerEnd", DoubleValue(txPower));
    wifiPhy.Set("RxSensitivity", DoubleValue(rxSensitivityDist(gen)));

    WifiHelper wifiHelper;
    wifiHelper.SetStandard(WIFI_STANDARD_80211ax);
    wifiHelper.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                   "DataMode", StringValue("HeMcs11"),
                                   "ControlMode", StringValue("HeMcs0"));

    /* AP之间有线连接 */
    CsmaHelper csma;
    csma.SetChannelAttribute("DataRate", StringValue("100Mbps"));
    csma.SetChannelAttribute("Delay", TimeValue(NanoSeconds(6560)));
    NetDeviceContainer csmaDevices = csma.Install(apNodes);

    //初始化链路层
    NetDeviceContainer staDevices[nApNodes];
    NetDeviceContainer apDevices[nApNodes];

    for (int i = 0; i < nApNodes; ++i) {
        std::stringstream ss;
        ss << "Network-" << i + 1;
        Ssid ssid = Ssid(ss.str());

        // AP配置
        WifiMacHelper apMac;
        apMac.SetType("ns3::ApWifiMac",
                  "Ssid", SsidValue(ssid),
                  "BeaconGeneration", BooleanValue(true));

        apDevices[i] = wifiHelper.Install(wifiPhy, apMac, apNodes.Get(i));

        // STA配置
        WifiMacHelper staMac;
        staMac.SetType("ns3::StaWifiMac",
                   "Ssid", SsidValue(ssid),
                   "ActiveProbing", BooleanValue(false));
    
        staDevices[i] = wifiHelper.Install(wifiPhy, staMac, staNodes[i]);

    }


    /*****internet协议栈*****/
    InternetStackHelper internet;
    for (int i = 0; i < nApNodes; ++i) {
        internet.Install(staNodes[i]);
    }
    internet.Install(apNodes);


    // 在AP节点上启用IP转发
    for (int i = 0; i < nApNodes; ++i) {
        Ptr<Ipv4> ipv4 = apNodes.Get(i)->GetObject<Ipv4>();
        Ptr<Ipv4L3Protocol> ipv4L3 = ipv4->GetObject<Ipv4L3Protocol>();
        ipv4L3->SetAttribute("IpForward", BooleanValue(true));
    }

    // 网络层IP地址分配
    Ipv4AddressHelper address;
    Ipv4InterfaceContainer staInterfaces[nApNodes];
    Ipv4InterfaceContainer apInterfaces[nApNodes];

    for (int i = 0; i < nApNodes; ++i) {
        std::stringstream ss;
        ss << "10.1." << i + 1 << ".0";
        address.SetBase(ss.str().c_str(), "255.255.255.0");
        apInterfaces[i] = address.Assign(apDevices[i]);
        staInterfaces[i] = address.Assign(staDevices[i]);
    }

    Ipv4AddressHelper addressCsma;
    addressCsma.SetBase("10.1.13.0", "255.255.255.0");
    Ipv4InterfaceContainer apCsmaInterfaces = addressCsma.Assign(csmaDevices);

    // 不使用全局路由，使用静态路由
    Ipv4StaticRoutingHelper staticRoutingHelper;

    // STA节点路由
    for (int i = 0; i < nApNodes; i++) {
        for (int j = 0; j < StaNode; j++) {
            Ptr<Ipv4StaticRouting> staStaticRouting = staticRoutingHelper.GetStaticRouting(staNodes[i].Get(j)->GetObject<Ipv4>());
        
            // 添加一条路由，将所有流量（0.0.0.0/0）发送到AP
            staStaticRouting->AddNetworkRouteTo(Ipv4Address("0.0.0.0"), Ipv4Mask("0.0.0.0"), apInterfaces[i].GetAddress(0), 1);
        }
    }

    // AP节点路由
    for (int i = 0; i < nApNodes; i++) {
        Ptr<Ipv4StaticRouting> apStaticRouting = staticRoutingHelper.GetStaticRouting(apNodes.Get(i)->GetObject<Ipv4>());
    
        // 添加到其他AP的STA网络的路由
        for (int k = 0; k < nApNodes; k++) {
           std::stringstream ss;
           ss << "10.1." << k + 1 << ".0";
           if (k != i) {
              apStaticRouting->AddNetworkRouteTo(Ipv4Address(ss.str().c_str()), Ipv4Mask("255.255.255.0"),
                                               apCsmaInterfaces.GetAddress(k), 2);
           }else {
            // 添加到自己的STA网络的路由
            apStaticRouting->AddNetworkRouteTo(Ipv4Address(ss.str().c_str()), Ipv4Mask("255.255.255.0"),
                                               Ipv4Address("0.0.0.0"), 1);
           }
        }
    }

    std::vector<Ptr<PacketSink>> staSinks(nStaNodes); // Create a vector to store PacketSink for each STA
    int baseReceivePort = 10000; // 为接收设置起始端口

    // 为每个网络的每个STA节点创建PacketSink
    for (int n = 0; n < nApNodes; n++) {
        for (int i = 0; i < StaNode; i++) {
            int receivePort = baseReceivePort + i + (n * StaNode); // 为每个STA分配一个唯一的接收端口
            InetSocketAddress sinkAddress = InetSocketAddress(staInterfaces[n].GetAddress(i), receivePort);
            std::cout << "Network " << n << ", Binding STA " << i << " to receive on port " << receivePort 
                      << " with IP " << staInterfaces[n].GetAddress(i) << std::endl;
            PacketSinkHelper sinkHelper("ns3::UdpSocketFactory", sinkAddress);
            ApplicationContainer sinkApp = sinkHelper.Install(staNodes[n].Get(i));
            staSinks[n * StaNode + i] = DynamicCast<PacketSink>(sinkApp.Get(0)); // 存储每个STA的PacketSink

            if (!staSinks[n * StaNode + i]) {
                std::cerr << "Error: Failed to initialize PacketSink for Network " << n << ", STA " << i << std::endl;
                return 1;  // 提前终止以检查错误
            }
        }
    }
    
    // Initialize lastTotalRx for each node
    std::vector<uint64_t> lastTotalRxSta(nStaNodes, 0); // Store the last received bytes for each STA
    for (size_t i = 0; i < staSinks.size(); ++i)
        lastTotalRxSta[i] = staSinks[i]->GetTotalRx(); // Initialize lastTotalRx


    /*****sta间随机发送程序*****/
    std::vector<std::pair<uint32_t, uint32_t>> allPossionPairs;
    for (int i = 0; i < nApNodes; ++i) {
        for (int j = 0; j < nApNodes; ++j) {
            if (i != j) {
                for (int k = 0; k < StaNode; ++k) {
                    for (int l = 0; l < StaNode; ++l) {
                        allPossionPairs.push_back({i * StaNode + k, j * StaNode + l});
                    }
                }
            }
        }
    }
    // 设置随机数生成器
    Ptr<UniformRandomVariable> random = CreateObject<UniformRandomVariable>();
    
    // 随机打乱所有可能的对
    std::shuffle(allPossionPairs.begin(), allPossionPairs.end(), gen);

    std::cout << "开始初始化通信对" << std::endl;

// 创建一个集合来跟踪已经建立的通信对
std::set<std::pair<uint32_t, uint32_t>> establishedPairs;

int pairsCount = 0;
for (const auto& pair : allPossionPairs) {
    if (pairsCount >= nS2S) break;

    uint32_t node1 = pair.first;
    uint32_t node2 = pair.second;

    // 检查是否已经存在反向的通信对
    if (establishedPairs.find(std::make_pair(node2, node1)) != establishedPairs.end()) {
        continue;  // 如果存在反向对，跳过当前对
    }

    uint32_t network1 = node1 / StaNode;
    uint32_t network2 = node2 / StaNode;
    uint32_t sta1 = node1 % StaNode;
    uint32_t sta2 = node2 % StaNode;

    // 获取两个STA的接收端口
    uint16_t port2 = baseReceivePort + sta2 + (network2 * StaNode);

    // 设置从STA1到STA2的Poisson应用
    Ptr<ModulatedExponentialApplication> app = CreateObject<ModulatedExponentialApplication>();
    app->SetRemote(staInterfaces[network2].GetAddress(sta2), port2);
    app->SetPacketSize(1448);
    double baseRate = 14480 * 8 * 10 * (std::uniform_real_distribution<>(2, 5)(gen)) / (1448 * 8); // packets per second
    double modulationAmplitude = baseRate * 0.5; // 50% of base rate
    double modulationPeriod = 10.0; // 10 seconds
    app->SetArrivalRate(baseRate, modulationAmplitude, modulationPeriod);
    staNodes[network1].Get(sta1)->AddApplication(app);
    app->SetStartTime(Seconds(1.0));
    app->SetStopTime(Seconds(21.0));

    // 将这对通信节点添加到已建立的集合中
    establishedPairs.insert(std::make_pair(node1, node2));

    pairsCount++;
}
 
    // MAC跟踪
    Config::Connect("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Mac/MacRx", 
                   MakeCallback(&MacRxTrace));
    Config::Connect("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Mac/MacTx", 
                   MakeCallback(&MacTxTrace));

     // 设置 FlowMonitor 以监控流量
    FlowMonitorHelper flowMonitorHelper;
    Ptr<FlowMonitor> flowMonitor = flowMonitorHelper.InstallAll();
    flowMonitor->CheckForLostPackets();
    Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(flowMonitorHelper.GetClassifier());
    std::map<FlowId, FlowMonitor::FlowStats> stats = flowMonitor->GetFlowStats();

    // 连接追踪源以跟踪数据包
    Config::Connect("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Mac/MacTx", MakeCallback(&TraceWifiPacket));
    Config::Connect("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Mac/MacRx", MakeCallback(&TraceWifiPacket));
    Config::Connect("/NodeList/*/$ns3::Ipv4L3Protocol/Tx", MakeCallback(&TraceIpPacket));
    Config::Connect("/NodeList/*/$ns3::Ipv4L3Protocol/Rx", MakeCallback(&TraceIpPacket));

    // ApplicationPauseResume appPauseResume(allApps);
    // for (double t = 0.0; t <= simulationTime; t += 1000.0)
    // {
    //     Simulator::Schedule(Seconds(t), &ApplicationPauseResume::PauseApps, &appPauseResume);
    //     Simulator::Schedule(Seconds(t + 2.0), &ApplicationPauseResume::ResumeApps, &appPauseResume);
    // }


    // 创建 DynamicChannelAllocator 对象
    DynamicChannelAllocator channelAllocator(apNodes, staNodes, nApNodes, StaNode, wifiPhy, availableChannels, flowMonitor, classifier,pathLossExponentDist(gen), txPower, rxSensitivityDist(gen));

    // 设置定期调用 AllocateChannels 方法
    for (double t = 0; t <= simulationTime; t += 5000.0)
    {
         Simulator::Schedule(Seconds(t), &DynamicChannelAllocator::AllocateChannels, &channelAllocator);
    }
   

    /* Start Simulation */ 
    std::cout << "Starting simulation..." << std::endl;

    // 创建PeriodicUpdate对象并开始周期性更新
    PeriodicUpdate periodicUpdater(apNodes, staNodes, nApNodes, StaNode, staSinks, lastTotalRxSta, flowMonitor, classifier, pathLossExponentDist(gen));
    Simulator::Schedule(Seconds(1), &PeriodicUpdate::Start, &periodicUpdater);


    Simulator::Stop(Seconds(simulationTime));

    Simulator::Run();
    Simulator::Destroy();
    return 0;

}